"""Validated document metadata and source paths for the local corpus."""

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

TOKEN_PATTERN = r"^[a-z][a-z0-9_-]{0,62}$"
VERSION_PATTERN = r"^[a-z0-9][a-z0-9_.-]{0,31}$"
Token = Annotated[str, StringConstraints(pattern=TOKEN_PATTERN)]
Version = Annotated[str, StringConstraints(pattern=VERSION_PATTERN)]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
LOWARA_SHA256 = "5c1a4a3e34a4ceb95fa77f47c692a65a94375aae1ee1e46fcef48029c9785143"


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_relative(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not path.parts
        or path.is_absolute()
        or path.as_posix() != value
        or any(
            part in {".", ".."}
            or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", part)
            or part.endswith(".")
            for part in path.parts
        )
    ):
        raise ValueError("Chemin relatif du corpus invalide.")
    return path


def resolve_under(root: Path, value: str) -> Path:
    root = root.resolve()
    path = root.joinpath(*safe_relative(value).parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Chemin situé hors du répertoire du corpus.")
    return path


class DocumentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: Token
    document_version: Version
    title: str = Field(min_length=1, max_length=200)
    equipment_type: Token
    equipment_id: Token | None = None
    document_type: Token
    source_file: str
    sha256: Digest
    access_groups: tuple[Token, ...] = Field(min_length=1, max_length=32)
    provenance: str = Field(min_length=1, max_length=300)
    synthetic: bool

    @field_validator("source_file")
    @classmethod
    def validate_source(cls, value: str) -> str:
        if safe_relative(value).suffix.lower() != ".pdf":
            raise ValueError("La source doit être un PDF.")
        return value

    @field_validator("title", "provenance")
    @classmethod
    def validate_description(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("La valeur doit être renseignée.")
        return value

    @field_validator("access_groups")
    @classmethod
    def validate_groups(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(values)) != len(values):
            raise ValueError("Les groupes d’accès doivent être distincts.")
        return tuple(sorted(values))

    @field_validator("sha256")
    @classmethod
    def exclude_lowara(cls, value: str) -> str:
        if value == LOWARA_SHA256:
            raise ValueError("Le manuel Lowara est réservé à la Partie I.")
        return value

    @property
    def key(self) -> tuple[str, str]:
        return self.document_id, self.document_version


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Annotated[int, Field(strict=True, ge=1, le=1)] = 1
    documents: list[DocumentSpec] = Field(min_length=1)

    @field_validator("documents")
    @classmethod
    def distinct_documents(cls, specs: list[DocumentSpec]) -> list[DocumentSpec]:
        for values in ([spec.key for spec in specs], [spec.sha256 for spec in specs]):
            if len(set(values)) != len(values):
                raise ValueError("Le manifeste contient une version ou un PDF en double.")
        return specs


def discover(
    source: Path,
    *,
    version: str,
    equipment_type: str,
    equipment_id: str | None,
    document_type: str,
    access_groups: list[str],
    provenance: str,
    synthetic: bool,
    document_id: str | None = None,
) -> tuple[Path, Manifest]:
    if source.is_file():
        root, paths = source.parent, [source]
    elif source.is_dir() and document_id is None:
        root = source
        paths = sorted(path for path in root.iterdir() if path.suffix.lower() == ".pdf")
    else:
        raise ValueError("Source PDF ou dossier invalide.")
    specs = []
    for path in paths:
        path = resolve_under(root, path.name)
        slug = re.sub(r"[^a-z0-9_-]+", "_", path.stem.lower()).strip("_")
        specs.append(
            DocumentSpec(
                document_id=document_id or f"doc_{slug}",
                document_version=version,
                title=path.stem.replace("_", " "),
                equipment_type=equipment_type,
                equipment_id=equipment_id,
                document_type=document_type,
                source_file=path.name,
                sha256=sha256_file(path),
                access_groups=tuple(access_groups),
                provenance=provenance,
                synthetic=synthetic,
            )
        )
    return root, Manifest(documents=specs)


def load_manifest(path: Path) -> Manifest:
    return Manifest.model_validate_json(path.read_bytes())


def save_manifest(path: Path, manifest: Manifest) -> None:
    path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
