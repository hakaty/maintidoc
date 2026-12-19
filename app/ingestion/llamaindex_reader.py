"""LlamaIndex entry point for PDF extraction (M8 section 1.1).

Honest accounting (see docs/00_conformite.md): PyMuPDF does the actual
byte-level PDF parsing -- text blocks, embedded-image XObjects (with
SMask compositing), vector-drawing clustering, and per-cell table-grid
detection. There is no LlamaIndex-native reader that extracts tables as
structured grids or classifies pictograms vs. figures the way this
project's maintenance-manual domain needs (`llama_index.readers.file.
PyMuPDFReader` returns flat per-page text only). Reimplementing that
logic against a different library would not change WHAT is extracted,
only risk a regression in HOW -- so this module does not reimplement
PyMuPDF, it makes it reachable through LlamaIndex's own component
contracts instead:

- `MaintidocPDFReader` is a `llama_index.core.readers.base.BaseReader`
  subclass: its `load_data()` is the ONLY place the text/table/image/
  vector-figure extraction calls are made and chunked into nodes. There
  is exactly one code path -- `app.ingestion.pipeline.run_extraction()`
  calls this same reader instead of duplicating the sequence inline --
  so the reader's output cannot drift from the pipeline's.
- `TableRowSplitter`/`ImageDescriptionAttacher` style per-type transforms
  were considered but rejected: `chunk_documents()` already wraps
  `llama_index.core.node_parser.SentenceSplitter`, a real
  `TransformComponent`, for the text side; tables and images are each a
  single deterministic node per table/image (no further "transform" step
  applies to them -- splitting a table grid or an image into smaller
  nodes is not meaningful the way splitting running text is).
"""

from dataclasses import dataclass
from pathlib import Path

import pymupdf
from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import BaseNode

from app.ingestion.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, chunk_documents
from app.ingestion.extract_images import (
    DEFAULT_ICON_MAX_PX,
    DEFAULT_LOGO_PAGE_RATIO,
    DEFAULT_MIN_IMAGE_PX,
    ExtractedImage,
    SkippedImage,
    extract_images,
    image_to_node,
)
from app.ingestion.extract_tables import extract_tables, table_to_node
from app.ingestion.extract_text import extract_text
from app.ingestion.extract_vector_figures import (
    DEFAULT_CLUSTER_MARGIN_PT,
    DEFAULT_MIN_AREA_PT2,
    extract_vector_figures,
)
from app.ingestion.ocr import OCRSettings, read_scanned_pages
from app.ingestion.repeated_lines import detect_repeated_lines, remove_repeated_lines


@dataclass
class ReaderParams:
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    min_image_px: int = DEFAULT_MIN_IMAGE_PX
    logo_page_ratio: float = DEFAULT_LOGO_PAGE_RATIO
    icon_max_px: int = DEFAULT_ICON_MAX_PX
    vector_min_area: float = DEFAULT_MIN_AREA_PT2
    vector_cluster_margin: float = DEFAULT_CLUSTER_MARGIN_PT


class MaintidocPDFReader(BaseReader):
    """Loads text/table/image/vector-figure nodes from one PDF.

    `load_data()` matches `BaseReader`'s contract (`list[BaseNode]`, one
    call per file). The manifest-only bookkeeping `run_extraction()` also
    needs (skipped images, scanned pages, repeated header/footer lines,
    per-type counts) is not part of that contract, so it is kept on the
    instance after the call as `last_*` attributes rather than forcing an
    artificial return type on a standard LlamaIndex interface.
    """

    def __init__(
        self, media_dir: Path, params: ReaderParams | None = None, ocr: OCRSettings | None = None
    ) -> None:
        self.media_dir = media_dir
        self.params = params or ReaderParams()
        self.ocr = ocr
        self.last_skipped_images: list[SkippedImage] = []
        self.last_scanned_pages: list[int] = []
        self.last_ocr_pages: list[int] = []
        self.last_repeated_lines: dict[int, str] = {}
        self.last_text_chunk_count = 0
        self.last_table_count = 0
        self.last_image_count = 0
        self.last_images_by_source: dict[str, int] = {}
        self.last_images_by_kind: dict[str, int] = {}

    def load_data(
        self, file: str | Path, extra_info: dict | None = None, pdf_sha256: str | None = None
    ) -> list[BaseNode]:
        pdf_path = Path(file)
        if pdf_sha256 is None:
            from app.ingestion.pipeline import _sha256_file

            pdf_sha256 = _sha256_file(pdf_path)
        params = self.params

        # extract_text first: repeated_lines is detected from its output and
        # threaded into every other extractor so captions never pick up a
        # running header/footer (see app.ingestion.pipeline for why text,
        # not tables, runs first despite find_tables() being the costlier
        # call -- either order warms the shared bbox cache the same way).
        documents = extract_text(pdf_path, pdf_sha256)
        ocr_pages: dict[int, int] = {}
        if self.ocr is not None:
            documents, ocr_pages = read_scanned_pages(pdf_path, documents, self.ocr)
            native_documents = [doc for doc in documents if not doc.metadata.get("scanned")]
            repeated_lines = (
                detect_repeated_lines(native_documents, min_page_ratio=0.75)
                if len(native_documents) > 1 else {}
            )
        else:
            repeated_lines = detect_repeated_lines(documents)
        repeated_patterns = frozenset(repeated_lines)
        cleaned_documents = remove_repeated_lines(documents, repeated_lines)

        tables = extract_tables(pdf_path, pdf_sha256, repeated_patterns)
        images, skipped_images = extract_images(
            pdf_path,
            pdf_sha256,
            self.media_dir,
            params.min_image_px,
            params.logo_page_ratio,
            params.icon_max_px,
            repeated_patterns,
        )

        table_bboxes_by_page: dict[int, list[pymupdf.Rect]] = {}
        for table in tables:
            table_bboxes_by_page.setdefault(table.page, []).append(pymupdf.Rect(table.bbox))

        embedded_bboxes_by_page: dict[int, list[pymupdf.Rect]] = {}
        for image in images:
            embedded_bboxes_by_page.setdefault(image.page, []).append(pymupdf.Rect(image.bbox))

        vector_figures = extract_vector_figures(
            pdf_path,
            pdf_sha256,
            self.media_dir,
            table_bboxes_by_page,
            embedded_bboxes_by_page,
            params.vector_min_area,
            params.vector_cluster_margin,
            repeated_patterns=repeated_patterns,
        )
        all_images = images + vector_figures
        if ocr_pages:
            all_images.extend(self._preserve_scan_images(pdf_path, pdf_sha256, ocr_pages, images))

        image_ids_by_page: dict[int, list[str]] = {}
        for image in all_images:
            image_ids_by_page.setdefault(image.page, []).append(image.image_id)

        table_ids_by_page: dict[int, list[str]] = {}
        for table in tables:
            table_ids_by_page.setdefault(table.page, []).append(table.table_id)

        chunks = chunk_documents(
            cleaned_documents,
            pdf_sha256,
            str(pdf_path),
            image_ids_by_page,
            table_ids_by_page,
            chunk_size=params.chunk_size,
            chunk_overlap=params.chunk_overlap,
        )
        if ocr_pages:
            ocr_metadata = {
                doc.metadata["page"]: {
                    name: doc.metadata[name]
                    for name in ("text_origin", "ocr_engine", "ocr_language", "ocr_dpi")
                }
                for doc in documents if doc.metadata.get("text_origin") == "ocr"
            }
            for chunk in chunks:
                chunk.metadata.update(ocr_metadata.get(chunk.metadata["page"], {}))

        nodes: list[BaseNode] = list(chunks)
        nodes.extend(table_to_node(table, pdf_sha256, str(pdf_path)) for table in tables)
        nodes.extend(image_to_node(image, pdf_sha256, str(pdf_path)) for image in all_images)

        images_by_source: dict[str, int] = {}
        images_by_kind: dict[str, int] = {}
        for image in all_images:
            images_by_source[image.source] = images_by_source.get(image.source, 0) + 1
            images_by_kind[image.kind] = images_by_kind.get(image.kind, 0) + 1

        self.last_skipped_images = skipped_images
        self.last_scanned_pages = sorted(
            document.metadata["page"] for document in documents if document.metadata["scanned"]
        )
        self.last_ocr_pages = sorted(ocr_pages)
        self.last_repeated_lines = repeated_lines
        self.last_text_chunk_count = len(chunks)
        self.last_table_count = len(tables)
        self.last_image_count = len(all_images)
        self.last_images_by_source = images_by_source
        self.last_images_by_kind = images_by_kind

        return nodes

    def _preserve_scan_images(
        self,
        pdf_path: Path,
        pdf_sha256: str,
        ocr_pages: dict[int, int],
        images: list[ExtractedImage],
    ) -> list[ExtractedImage]:
        from app.ingestion.pipeline import _sha256_file

        additional = []
        self.media_dir.mkdir(parents=True, exist_ok=True)
        with pymupdf.open(pdf_path) as document:
            for page_number, dpi in ocr_pages.items():
                page = document[page_number - 1]
                full_page_exists = any(
                    (image.page == page_number or page_number in image.other_pages)
                    and (pymupdf.Rect(image.bbox) & page.rect).get_area()
                    >= 0.85 * page.rect.get_area()
                    for image in images
                )
                if full_page_exists:
                    continue
                image_id = f"{pdf_sha256[:8]}_p{page_number}_scan"
                image_path = self.media_dir / f"{image_id}.png"
                pixmap = page.get_pixmap(dpi=dpi, alpha=False)
                pixmap.save(image_path)
                additional.append(ExtractedImage(
                    image_id=image_id, page=page_number, image_path=image_path,
                    width=pixmap.width, height=pixmap.height, sha256=_sha256_file(image_path),
                    bbox=tuple(page.rect), caption="Page numérisée", source="scan_render",
                ))
        return additional
