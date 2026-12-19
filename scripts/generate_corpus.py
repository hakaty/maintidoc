"""Render the 36 original MaintiDoc teaching documents from authored content."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

import pymupdf
from PIL import Image, ImageDraw
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

from app.corpus.manifest import DocumentSpec, Manifest, resolve_under, save_manifest, sha256_file

CATALOG = Path("data/corpus/content.json")
CATEGORIES = {
    "manual": "Manuel d’utilisation",
    "procedure": "Procédure de maintenance sur maquette",
    "troubleshooting": "Guide de dépannage documentaire",
    "datasheet": "Fiche technique fictive",
    "diagram": "Schéma et figures",
    "report": "Fiche d’intervention fictive",
}
PALETTES = {
    "azur40": "#1f62b2",
    "azur42": "#753eaa",
    "brume90": "#277457",
    "nectar41": "#bf5c21",
    "nectar43": "#a7741b",
    "silex70": "#526274",
}
WIDTH, HEIGHT = 595, 842


def paragraph(canvas: Canvas, text: str, x: int, top: int, width: int, size: int) -> int:
    style = ParagraphStyle("document", fontName="Helvetica", fontSize=size, leading=size + 6)
    block = Paragraph(escape(text.replace("\u00ad", "")), style)
    _, height = block.wrap(width, HEIGHT)
    block.drawOn(canvas, x, top - height)
    return int(top - height)


def diagram(entry: dict, order: int) -> Image.Image:
    colors = ("#f0f4f8", "#e5ebf1", PALETTES[entry["equipment_id"]])
    fill, grid, accent = colors
    image = Image.new("RGB", (900, 300), fill)
    draw = ImageDraw.Draw(image)
    for x in range(24, 900, 40):
        draw.line((x, 24, x, 276), fill=grid, width=1)
    for y in range(24, 300, 40):
        draw.line((24, y, 876, y), fill=grid, width=1)
    for index, x in enumerate((155, 450, 745)):
        label = entry["labels"][index]
        category = entry["document_type"]
        y = 112 if (index + order) % 2 else 146
        if index:
            draw.line((x - 205, 127, x - 94, y), fill=accent, width=9)
            draw.polygon(((x - 104, y - 14), (x - 76, y), (x - 104, y + 14)), fill=accent)
        box = (x - 75, y - 60, x + 75, y + 60)
        if category == "diagram" and "triangle" in label:
            draw.polygon(((x, y - 64), (x - 69, y + 60), (x + 69, y + 60)), fill=accent)
        elif category == "diagram" and "losange" in label:
            draw.polygon(((x, y - 70), (x - 68, y), (x, y + 70), (x + 68, y)), fill=accent)
        elif "roue" in label or "spirale" in label or "anneau" in label:
            draw.ellipse(box, outline=accent, width=14)
            draw.arc((x - 44, y - 40, x + 44, y + 40), 20, 330, fill=accent, width=7)
        else:
            draw.rounded_rectangle(box, radius=12 + index * 4, outline=accent, width=8)
            for line in range(2 + (order + index) % 4):
                left = x - 34 + line * 15
                draw.line((left, y - 23, left + 6, y + 23), fill=accent, width=4)
        draw.text((x, 242), label, fill="#172b48", anchor="mm", font_size=24)
    return image


def scan_raster(text: str) -> bytes:
    output = BytesIO()
    canvas = Canvas(output, pagesize=(WIDTH, HEIGHT), invariant=1)
    canvas.setFont("Helvetica-Bold", 25)
    canvas.drawString(54, 755, "ARCHIVE PÉDAGOGIQUE NUMÉRISÉE")
    top = 690
    for line in text.splitlines():
        top = paragraph(canvas, line, 54, top, WIDTH - 108, 17) - 12
    canvas.save()
    with pymupdf.open(stream=output.getvalue(), filetype="pdf") as document:
        return document[0].get_pixmap(dpi=165).tobytes("png")


def make_pdf(path: Path, entry: dict, order: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas = Canvas(str(path), pagesize=(WIDTH, HEIGHT), invariant=1, pageCompression=1)
    canvas.setTitle(entry["title"])
    canvas.setAuthor("MaintiDoc – corpus pédagogique fictif")
    canvas.setFillColor(HexColor(PALETTES[entry["equipment_id"]]))
    canvas.rect(0, 711, WIDTH, 131, fill=1, stroke=0)
    canvas.setFillColor(HexColor("#ffffff"))
    canvas.setFont("Helvetica-Bold", 11)
    canvas.drawString(43, 798, "DOCUMENT SYNTHÉTIQUE • PROJET PÉDAGOGIQUE MAINTIDOC")
    canvas.setFont("Helvetica", 11)
    canvas.drawString(43, 761, CATEGORIES[entry["document_type"]])
    canvas.drawString(
        43, 736, f"{entry['equipment_id'].upper()}    Édition {entry['document_version']}"
    )
    canvas.setFillColor(HexColor("#172b48"))
    top = paragraph(canvas, entry["title"], 43, 677, 509, 22)
    paragraph(canvas, entry["body"], 43, top - 20, 509, 13)
    for offset in (0, 25, 50):
        canvas.line(43, 480 - offset, 552, 480 - offset)
    for x in (43, 273, 552):
        canvas.line(x, 430, x, 480)
    for y, left, right in (
        (464, "Repère du scénario", "Valeur de la fiche"),
        (439, entry["key"], entry["value"]),
    ):
        canvas.drawString(55, y, left)
        canvas.drawString(285, y, right)
    canvas.drawImage(ImageReader(diagram(entry, order)), 43, 194, 509, 170)
    canvas.drawString(43, 174, f"Figure 1 - {entry['value']} sur {entry['equipment_id'].upper()}")
    paragraph(
        canvas,
        "Scénario fictif. Usage pédagogique uniquement, hors matériel réel.",
        43,
        72,
        509,
        10,
    )
    if scan := entry.get("scan"):
        canvas.showPage()
        canvas.drawImage(ImageReader(BytesIO(scan_raster(scan))), 0, 0, WIDTH, HEIGHT)
    canvas.save()


def generate(catalog: Path, output: Path) -> Manifest:
    entries = json.loads(catalog.read_text(encoding="utf-8"))
    specs = []
    for order, entry in enumerate(entries):
        relative = f"pdf/{entry['document_id']}/{entry['document_version']}.pdf"
        path = resolve_under(output, relative)
        make_pdf(path, entry, order)
        specs.append(
            DocumentSpec(
                **{
                    field: entry[field]
                    for field in (
                        "document_id",
                        "document_version",
                        "title",
                        "equipment_type",
                        "equipment_id",
                        "document_type",
                        "access_groups",
                    )
                },
                source_file=relative,
                sha256=sha256_file(path),
                provenance="MaintiDoc, création synthétique originale pour l'enseignement",
                synthetic=True,
            )
        )
    manifest = Manifest(documents=specs)
    save_manifest(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Générer les PDF pédagogiques synthétiques.")
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--output", type=Path, default=Path("data/corpus"))
    args = parser.parse_args()
    manifest = generate(args.catalog, args.output)
    print(f"{len(manifest.documents)} PDF synthétiques générés.")


if __name__ == "__main__":
    main()
