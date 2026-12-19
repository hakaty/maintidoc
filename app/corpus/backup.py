"""Portable M10 backups without executing SQL from the archive."""

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import sqlalchemy as sa
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.utils import metadata_dict_to_node

from app.corpus.index import CorpusIndex
from app.corpus.manifest import DocumentSpec, resolve_under, sha256_file

MAX_ARCHIVE_BYTES = 2 * 1024**3
MAX_CATALOG_BYTES = 256 * 1024**2


def _read_nodes(conn, store, spec: DocumentSpec) -> list[dict]:
    table = store._table_class.__table__
    rows = conn.execute(
        sa.select(
            table.c.text,
            table.c.metadata_,
            table.c.embedding,
        )
        .where(
            store.document_id_column(table.c.metadata_) == spec.document_id,
            table.c.metadata_["document_version"].astext == spec.document_version,
        )
        .order_by(table.c.node_id)
    )
    nodes = []
    for row in rows:
        node = metadata_dict_to_node(row.metadata_, text=row.text)
        node.embedding = [float(value) for value in row.embedding]
        nodes.append(node.to_dict())
    return nodes


def _files(record: dict, nodes: list[dict]) -> set[str]:
    release = record["release"]
    return {
        f"{release}/source.pdf",
        *(node["metadata"]["image_path"] for node in nodes if node["metadata"].get("image_path")),
    }


def export_corpus(index: CorpusIndex, output: Path) -> int:
    index.initialize()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError("Une archive existe déjà à cette destination.")
    with NamedTemporaryFile(dir=output.parent, suffix=".zip", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with ZipFile(temporary, "w", ZIP_DEFLATED) as archive, index.text.client.connect() as conn:
            conn = conn.execution_options(isolation_level="REPEATABLE READ")
            records = conn.scalars(
                sa.select(index.catalog.c.record).order_by(
                    index.catalog.c.document_id, index.catalog.c.document_version
                )
            ).all()
            entries = []
            for record in records:
                spec = DocumentSpec.model_validate(record["spec"])
                texts = _read_nodes(conn, index.text, spec)
                images = _read_nodes(conn, index.images, spec)
                files = {}
                for name in sorted(_files(record, texts + images)):
                    path = resolve_under(index.root, name)
                    files[name] = sha256_file(path)
                    archive.write(path, "files/" + name)
                entries.append({"record": record, "texts": texts, "images": images, "files": files})
            archive.writestr(
                "index.json",
                json.dumps(
                    {"version": 1, "profile": index.profile, "documents": entries},
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                ),
            )
        temporary.rename(output)
    finally:
        temporary.unlink(missing_ok=True)
    return len(entries)


def _restore_file(archive: ZipFile, root: Path, name: str, checksum: str) -> None:
    target = resolve_under(root, name)
    if target.exists():
        if sha256_file(target) != checksum:
            raise ValueError("Le fichier de restauration existe avec une autre empreinte.")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.{uuid4().hex}.tmp")
    try:
        with archive.open("files/" + name) as source, temporary.open("xb") as destination:
            shutil.copyfileobj(source, destination)
        with temporary.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != checksum:
            raise ValueError("Empreinte invalide dans l’archive.")
        if target.exists():
            if sha256_file(target) != checksum:
                raise ValueError("Fichier ajouté en parallèle avec une autre empreinte.")
        else:
            temporary.rename(target)
    finally:
        temporary.unlink(missing_ok=True)


def restore_corpus(index: CorpusIndex, source: Path) -> int:
    index.initialize()
    restored = 0
    with ZipFile(source) as archive:
        members = archive.infolist()
        names = {item.filename for item in members}
        if (
            len(names) != len(members)
            or sum(item.file_size for item in members) > MAX_ARCHIVE_BYTES
        ):
            raise ValueError("Archive trop volumineuse ou membres dupliqués.")
        if archive.getinfo("index.json").file_size > MAX_CATALOG_BYTES:
            raise ValueError("Catalogue d’archive trop volumineux.")
        payload = json.loads(archive.read("index.json"))
        if payload["version"] != 1 or payload["profile"] != index.profile:
            raise ValueError("Version d’archive ou profil d’index incompatible.")
        records = payload["documents"]
        required = {"index.json"}
        keys = set()
        for entry in records:
            spec = DocumentSpec.model_validate(entry["record"]["spec"])
            if spec.key in keys:
                raise ValueError("Version documentaire dupliquée dans l’archive.")
            keys.add(spec.key)
            release = entry["record"]["release"]
            expected_prefix = (
                f"documents/doc-{spec.document_id}/version-{spec.document_version}/{spec.sha256}/"
            )
            if not release.startswith(expected_prefix) or "/" in release[len(expected_prefix) :]:
                raise ValueError("Chemin de publication incohérent dans l’archive.")
            assets = entry["files"]
            if assets.keys() != _files(entry["record"], entry["texts"] + entry["images"]):
                raise ValueError("Liste de fichiers d’archive incohérente.")
            if assets.get(f"{release}/source.pdf") != spec.sha256:
                raise ValueError("Empreinte du PDF incompatible avec le registre.")
            for name in assets:
                resolve_under(index.root, name)
                if name != f"{release}/source.pdf" and not name.startswith(f"{release}/media/"):
                    raise ValueError("Image d’archive hors de la publication.")
                required.add("files/" + name)
        if names != required:
            raise ValueError("Membres de l’archive différents de l’inventaire.")
        for entry in records:
            record = entry["record"]
            spec = DocumentSpec.model_validate(record["spec"])
            previous = index.get_record(spec)
            if previous is not None and previous != record:
                raise ValueError("La restauration doit cibler un schéma isolé.")
            for name, checksum in entry["files"].items():
                _restore_file(archive, index.root, name, checksum)
            if previous is None:
                texts = [TextNode.from_dict(node) for node in entry["texts"]]
                images = [TextNode.from_dict(node) for node in entry["images"]]
                restored += index.publish(spec, record, texts, images, expected=None)
    return restored
