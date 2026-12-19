"""Prepare source files and vectors before publishing each document revision."""

import json
import logging
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import monotonic
from uuid import NAMESPACE_URL, uuid4, uuid5

from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode

from app.corpus.index import CorpusIndex
from app.corpus.manifest import DocumentSpec, Manifest, resolve_under, sha256_file
from app.images.clip_encoder import ClipEncoder
from app.indexing.embedder import TextEmbedder, unload_ollama_models
from app.indexing.nodes import build_image_index_nodes, build_text_index_nodes
from app.ingestion.ocr import OCRSettings
from app.ingestion.pipeline import ExtractionParams, run_extraction

logger = logging.getLogger(__name__)


@dataclass
class IngestReport:
    indexed: list[dict] = field(default_factory=list)
    unchanged: list[tuple[str, str]] = field(default_factory=list)
    duplicates: list[tuple[str, str]] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    seconds: float = 0.0
    peak_text_vram_mb: float | None = None
    peak_clip_vram_mb: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PreparedRevision:
    spec: DocumentSpec
    previous: dict | None
    release: Path
    raw: list[dict]
    pages: int
    ocr_pages: list[int]
    counts: dict


def _build_text(raw: list[dict], spec: DocumentSpec):
    sha = spec.sha256
    text = build_text_index_nodes(raw, sha, spec.source_file)
    ocr_by_page = {
        row["metadata"]["page"]: {
            key: row["metadata"][key]
            for key in ("text_origin", "ocr_engine", "ocr_language", "ocr_dpi")
        }
        for row in raw
        if row["metadata"].get("text_origin") == "ocr"
    }
    for node in text:
        if node.metadata["content_type"] == "text":
            node.metadata.update(ocr_by_page.get(node.metadata["page"], {"text_origin": "native"}))
    return text


def _set_metadata(nodes: list[TextNode], spec: DocumentSpec) -> None:
    metadata = spec.model_dump(mode="json")
    namespace = uuid5(NAMESPACE_URL, f"maintidoc/{spec.document_id}/{spec.document_version}")
    for node in nodes:
        node.id_ = "e" + uuid5(namespace, node.node_id).hex
        node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id=spec.document_id)
        info = node.metadata
        info.update(metadata, element_id=node.node_id)
        if image_id := info.get("image_id"):
            info["image_id"] = "i" + uuid5(namespace, image_id).hex
        if table_id := info.get("table_id"):
            info["table_id"] = "t" + uuid5(namespace, table_id).hex
        for key, prefix in (("related_image_ids", "i"), ("related_table_ids", "t")):
            if key in info:
                info[key] = [prefix + uuid5(namespace, value).hex for value in info[key]]


def _prepare(
    index: CorpusIndex,
    source_root: Path,
    spec: DocumentSpec,
    previous: dict | None,
    ocr: OCRSettings,
) -> PreparedRevision:
    source = resolve_under(source_root, spec.source_file)
    if not source.is_file() or source.stat().st_size > 100 * 1024**2:
        raise ValueError("PDF absent ou supérieur à 100 Mio.")
    if sha256_file(source) != spec.sha256:
        raise ValueError("L’empreinte du PDF diffère du manifeste.")
    release = resolve_under(
        index.root,
        f"documents/doc-{spec.document_id}/version-{spec.document_version}/{spec.sha256}/{uuid4().hex}",
    )
    release.mkdir(parents=True, exist_ok=False)
    stored = release / "source.pdf"
    shutil.copyfile(source, stored)
    if sha256_file(stored) != spec.sha256:
        raise ValueError("Le PDF a changé pendant sa copie.")
    result = run_extraction(
        stored,
        release / "processed",
        release / "media",
        params=ExtractionParams(logo_page_ratio=1.01),
        ocr=ocr,
    )
    raw = [
        json.loads(line)
        for line in (result.processed_dir / "nodes.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    for row in raw:
        if row["metadata"]["content_type"] == "image":
            path = Path(row["image_path"]).resolve()
            if not path.is_relative_to(release / "media") or not path.is_file():
                raise ValueError("Image extraite hors de sa publication ou absente.")
            row["image_path"] = path.relative_to(index.root).as_posix()
    return PreparedRevision(
        spec,
        previous,
        release,
        raw,
        result.manifest["total_pages"],
        result.manifest["ocr_pages"],
        result.manifest["counts"],
    )


def _error(report: IngestReport, spec: DocumentSpec, exc: Exception) -> None:
    # Database and model errors can contain raw content or a connection string.
    kind = type(exc).__name__
    detail = str(exc) if kind in {"OCRError", "ValueError"} else ""
    report.errors["/".join(spec.key)] = f"{kind} : {detail}" if detail else kind
    logger.warning("Échec d’ingestion %s/%s (%s)", *spec.key, kind)


def _encode_images(
    index: CorpusIndex,
    batch: list[PreparedRevision],
    batch_size: int,
    report: IngestReport,
) -> list[tuple[PreparedRevision, list[TextNode]]]:
    clip = ClipEncoder(index.settings)
    prepared = []
    try:
        for job in batch:
            try:
                rows = [row for row in job.raw if row["metadata"]["content_type"] == "image"]
                paths = [resolve_under(index.root, row["image_path"]) for row in rows]
                vectors = clip.encode_images(paths, batch_size=batch_size) if paths else []
                by_id = {
                    row["metadata"]["image_id"]: vector
                    for row, vector in zip(rows, vectors, strict=True)
                }
                images = build_image_index_nodes(
                    job.raw, by_id, job.spec.sha256, job.spec.source_file
                )
                for image in images:
                    if image.metadata["page"] in job.ocr_pages:
                        image.metadata["text_origin"] = "scan_image"
                prepared.append((job, images))
            except Exception as exc:  # continue with other documents
                _error(report, job.spec, exc)
    finally:
        if clip.peak_vram_mb is not None:
            report.peak_clip_vram_mb = max(report.peak_clip_vram_mb or 0, clip.peak_vram_mb)
        clip.unload()
    return prepared


def _embed_and_publish(
    index: CorpusIndex,
    batch: list[tuple[PreparedRevision, list[TextNode]]],
    report: IngestReport,
) -> None:
    embedder = TextEmbedder(index.settings)
    try:
        for job, image_nodes in batch:
            try:
                spec = job.spec
                texts = _build_text(job.raw, spec)
                vectors = embedder.embed_texts([node.get_content() for node in texts])
                for node, vector in zip(texts, vectors, strict=True):
                    node.embedding = vector.tolist()
                _set_metadata(texts + image_nodes, spec)
                record = {
                    "spec": spec.model_dump(mode="json"),
                    "release": job.release.relative_to(index.root).as_posix(),
                    "profile": index.profile,
                    "stats": {
                        "pages": job.pages,
                        "ocr_pages": job.ocr_pages,
                        "passages": job.counts["text_chunks"],
                        "tables": job.counts["tables"],
                        "images": job.counts["images_kept"],
                        "text_nodes": len(texts),
                        "visual_nodes": len(image_nodes),
                    },
                }
                if index.publish(spec, record, texts, image_nodes, expected=job.previous):
                    report.indexed.append(record)
                else:
                    report.unchanged.append(spec.key)
            except Exception as exc:  # continue with other documents
                _error(report, job.spec, exc)
    finally:
        if embedder.peak_vram_mb is not None:
            report.peak_text_vram_mb = max(report.peak_text_vram_mb or 0, embedder.peak_vram_mb)
        embedder.unload()


def ingest(
    index: CorpusIndex,
    source_root: Path,
    manifest: Manifest,
    *,
    ocr: OCRSettings | None = None,
    document_batch: int = 12,
    clip_batch: int = 4,
    replace: bool = False,
) -> IngestReport:
    if not 1 <= document_batch <= 64 or not 1 <= clip_batch <= 32:
        raise ValueError("Tailles de lots d’ingestion hors limites.")
    started = monotonic()
    report = IngestReport()
    settings = ocr or OCRSettings()
    index.initialize()
    documents = manifest.documents
    for start in range(0, len(documents), document_batch):
        batch = []
        for spec in documents[start : start + document_batch]:
            try:
                prior = index.get_record(spec)
                source = resolve_under(source_root, spec.source_file)
                if not source.is_file() or sha256_file(source) != spec.sha256:
                    raise ValueError("PDF absent ou empreinte différente du manifeste.")
                if prior and prior["spec"] == spec.model_dump(mode="json"):
                    if prior["profile"] != index.profile:
                        raise ValueError("Profil d’index différent. Choisir un nouveau schéma.")
                    if not replace:
                        report.unchanged.append(spec.key)
                        continue
                elif prior and not replace:
                    raise ValueError(
                        "Version déjà publiée. Indiquer --replace ou créer une version."
                    )
                owner = index.matching_sha(spec)
                if owner is not None and owner != spec.key:
                    report.duplicates.append(spec.key)
                    continue
                batch.append(_prepare(index, source_root, spec, prior, settings))
            except Exception as exc:  # continue with other documents
                _error(report, spec, exc)
        if batch:
            unload_ollama_models(index.settings)
            _embed_and_publish(index, _encode_images(index, batch, clip_batch, report), report)
    report.seconds = round(monotonic() - started, 3)
    return report
