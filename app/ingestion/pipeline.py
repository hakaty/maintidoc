"""End-to-end extraction pipeline: PDF -> text/table/image nodes -> data/processed/<sha[:12]>/."""

import hashlib
import importlib.metadata
import json
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import pymupdf
from llama_index.core.schema import BaseNode, ImageNode, TextNode

from app.ingestion.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from app.ingestion.extract_images import (
    DEFAULT_ICON_MAX_PX,
    DEFAULT_LOGO_PAGE_RATIO,
    DEFAULT_MIN_IMAGE_PX,
)
from app.ingestion.extract_vector_figures import DEFAULT_CLUSTER_MARGIN_PT, DEFAULT_MIN_AREA_PT2
from app.ingestion.llamaindex_reader import MaintidocPDFReader, ReaderParams
from app.ingestion.ocr import OCRSettings

logger = logging.getLogger(__name__)

_NODE_CLASSES: dict[str, type[BaseNode]] = {"TextNode": TextNode, "ImageNode": ImageNode}


class CorruptedPdfError(Exception):
    pass


@dataclass
class ExtractionParams:
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    min_image_px: int = DEFAULT_MIN_IMAGE_PX
    logo_page_ratio: float = DEFAULT_LOGO_PAGE_RATIO
    icon_max_px: int = DEFAULT_ICON_MAX_PX
    vector_min_area: float = DEFAULT_MIN_AREA_PT2
    vector_cluster_margin: float = DEFAULT_CLUSTER_MARGIN_PT


@dataclass
class ExtractionResult:
    processed_dir: Path
    manifest: dict
    unchanged: bool


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _open_pdf_or_raise(pdf_path: Path) -> pymupdf.Document:
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:  # pymupdf raises its own error types on malformed files
        raise CorruptedPdfError(f"{pdf_path}: cannot be opened ({exc})") from exc
    if doc.is_encrypted:
        doc.close()
        raise CorruptedPdfError(f"{pdf_path}: PDF is encrypted/password-protected")
    try:
        if doc.page_count > 0:
            doc[0].get_text()
    except Exception as exc:
        doc.close()
        raise CorruptedPdfError(f"{pdf_path}: cannot be read ({exc})") from exc
    return doc


def node_to_line(node: BaseNode) -> str:
    return json.dumps(node.to_dict(), default=str, ensure_ascii=False)


def node_from_line(line: str) -> BaseNode:
    data = json.loads(line)
    cls = _NODE_CLASSES.get(data.get("class_name", "TextNode"), TextNode)
    return cls.from_dict(data)


def _library_versions() -> dict[str, str]:
    versions = {"pymupdf": pymupdf.__version__}
    for package in ("llama-index-core", "llama-index-readers-file"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unknown"
    return versions


def run_extraction(
    pdf_path: Path,
    processed_root: Path,
    media_dir: Path,
    params: ExtractionParams | None = None,
    force: bool = False,
    *,
    ocr: OCRSettings | None = None,
) -> ExtractionResult:
    params = params or ExtractionParams()
    parameters = asdict(params)
    if ocr is not None:
        parameters["ocr"] = asdict(ocr)

    if not pdf_path.is_file():
        raise CorruptedPdfError(f"{pdf_path}: file not found")

    pdf_sha256 = _sha256_file(pdf_path)
    doc = _open_pdf_or_raise(pdf_path)
    total_pages = doc.page_count
    doc.close()

    processed_dir = processed_root / pdf_sha256[:12]
    manifest_path = processed_dir / "manifest.json"
    nodes_path = processed_dir / "nodes.jsonl"

    if not force and manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("pdf_sha256") == pdf_sha256 and existing.get("parameters") == parameters:
            logger.info("unchanged: %s (sha256=%s)", pdf_path, pdf_sha256[:12])
            return ExtractionResult(processed_dir=processed_dir, manifest=existing, unchanged=True)

    # M8 section 1.1: the ONLY place text/table/image/vector-figure
    # extraction is invoked -- a llama_index.core.readers.base.BaseReader
    # subclass (app.ingestion.llamaindex_reader.MaintidocPDFReader),
    # instead of the sequence of PyMuPDF calls being duplicated here. See
    # that module's docstring for why PyMuPDF still does the byte-level
    # parsing underneath (no LlamaIndex-native reader extracts table grids
    # or classifies pictograms vs. figures for this domain).
    reader = MaintidocPDFReader(
        media_dir,
        ReaderParams(
            chunk_size=params.chunk_size,
            chunk_overlap=params.chunk_overlap,
            min_image_px=params.min_image_px,
            logo_page_ratio=params.logo_page_ratio,
            icon_max_px=params.icon_max_px,
            vector_min_area=params.vector_min_area,
            vector_cluster_margin=params.vector_cluster_margin,
        ),
        ocr=ocr,
    )
    nodes: list[BaseNode] = reader.load_data(pdf_path, pdf_sha256=pdf_sha256)

    processed_dir.mkdir(parents=True, exist_ok=True)
    with nodes_path.open("w", encoding="utf-8") as fh:
        for node in nodes:
            fh.write(node_to_line(node) + "\n")

    skipped_by_reason: dict[str, int] = {}
    for skipped in reader.last_skipped_images:
        skipped_by_reason[skipped.reason] = skipped_by_reason.get(skipped.reason, 0) + 1

    manifest = {
        "source_file": str(pdf_path),
        "pdf_sha256": pdf_sha256,
        "total_pages": total_pages,
        "extraction_date": datetime.now(UTC).isoformat(),
        "parameters": parameters,
        "counts": {
            "text_chunks": reader.last_text_chunk_count,
            "tables": reader.last_table_count,
            "images_kept": reader.last_image_count,
            "images_skipped": len(reader.last_skipped_images),
            "images_by_source": reader.last_images_by_source,
            "images_by_kind": reader.last_images_by_kind,
            "images_skipped_by_reason": skipped_by_reason,
        },
        "scanned_pages": reader.last_scanned_pages,
        "skipped_images": [asdict(skipped) for skipped in reader.last_skipped_images],
        "repeated_lines_removed": sorted(reader.last_repeated_lines.values()),
        "library_versions": _library_versions(),
    }
    if ocr is not None:
        manifest["ocr_pages"] = reader.last_ocr_pages
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return ExtractionResult(processed_dir=processed_dir, manifest=manifest, unchanged=False)
