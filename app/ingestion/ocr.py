"""Bounded local OCR for pages whose native text is not usable."""

import math
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from llama_index.core.schema import Document
from pymupdf.mupdf import FzErrorBase

from app.ingestion.extract_text import normalize_text


@dataclass(frozen=True)
class OCRSettings:
    language: str = "fra+eng"
    dpi: int = 165
    max_pixels: int = 8_000_000
    tessdata: str | None = None


class OCRError(RuntimeError):
    """An OCR page could not be processed completely."""


def needs_ocr(page: pymupdf.Page) -> bool:
    text = page.get_text()
    # Short headers do not mask an image-only body. Ordinary pages with
    # native text, including tables, are not submitted to OCR.
    native = sum(char.isalnum() for char in text)
    if native >= 32:
        return False
    area = page.rect.get_area()
    return area > 0 and any(
        (pymupdf.Rect(image["bbox"]) & page.rect).get_area() >= 0.25 * area
        for image in page.get_image_info()
    )


def bounded_dpi(page: pymupdf.Page, settings: OCRSettings) -> int:
    area = page.rect.get_area()
    if not math.isfinite(area) or area <= 0:
        raise OCRError("Dimensions de page invalides pour l’OCR.")
    dpi = min(settings.dpi, math.floor(71 * math.sqrt(settings.max_pixels / area)))
    if dpi < 72:
        raise OCRError("Page trop grande pour l’OCR dans le budget configuré.")
    return dpi


def read_scanned_pages(
    path: Path, documents: list[Document], settings: OCRSettings
) -> tuple[list[Document], dict[int, int]]:
    updated = list(documents)
    recognized: dict[int, int] = {}
    with pymupdf.open(path) as pdf:
        for page in pdf:
            if not needs_ocr(page):
                continue
            try:
                dpi = bounded_dpi(page, settings)
                layer = page.get_textpage_ocr(
                    language=settings.language,
                    dpi=dpi,
                    full=True,
                    tessdata=settings.tessdata,
                )
                text = normalize_text(page.get_text(textpage=layer))
            except (FzErrorBase, RuntimeError, ValueError) as exc:
                raise OCRError(f"OCR impossible à la page {page.number + 1}.") from exc
            if not any(char.isalnum() for char in text):
                raise OCRError(f"Aucun texte reconnu à la page {page.number + 1}.")
            number = page.number + 1
            updated[page.number] = Document(
                text=text,
                metadata={
                    **documents[page.number].metadata,
                    "scanned": True,
                    "text_origin": "ocr",
                    "ocr_engine": "tesseract",
                    "ocr_language": settings.language,
                    "ocr_dpi": dpi,
                },
            )
            recognized[number] = dpi
    return updated, recognized
