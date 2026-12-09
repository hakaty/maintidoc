"""Exports docs/NOTE_TECHNIQUE.md to docs/NOTE_TECHNIQUE.docx (python-docx,
no system dependency -- no LibreOffice/pandoc install needed).

Deliberately a minimal Markdown subset: headings (#/##), pipe tables, the
one architecture image, and plain paragraphs -- exactly what
NOTE_TECHNIQUE.md actually uses. Not a general Markdown-to-docx converter.

Usage: python -m scripts.export_note_technique
"""

from pathlib import Path

from docx import Document
from docx.shared import Inches

SOURCE_PATH = Path("docs/NOTE_TECHNIQUE.md")
OUTPUT_PATH = Path("docs/NOTE_TECHNIQUE.docx")
IMAGE_PATTERN = "docs/design/architecture.png"


def _is_table_line(line: str) -> bool:
    return line.strip().startswith("|")


def _parse_table_row(line: str) -> list[str]:
    cells = line.strip().strip("|").split("|")
    return [cell.strip() for cell in cells]


def _add_table(document: Document, lines: list[str]) -> None:
    separator_chars = {"|", "-", " ", ":"}
    rows = [_parse_table_row(line) for line in lines if not set(line.strip()) <= separator_chars]
    if not rows:
        return
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Light Grid Accent 1"
    for r, row in enumerate(rows):
        for c, cell_text in enumerate(row):
            if c < len(table.rows[r].cells):
                table.rows[r].cells[c].text = cell_text


def convert(source_path: Path = SOURCE_PATH, output_path: Path = OUTPUT_PATH) -> Path:
    document = Document()
    lines = source_path.read_text(encoding="utf-8").splitlines()

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if IMAGE_PATTERN in stripped and stripped.startswith("Diagramme"):
            document.add_paragraph(stripped)
            image_path = Path(IMAGE_PATTERN)
            if image_path.is_file():
                document.add_picture(str(image_path), width=Inches(6.5))
            i += 1
            continue

        if stripped.startswith("# "):
            document.add_heading(stripped[2:], level=0)
        elif stripped.startswith("## "):
            document.add_heading(stripped[3:], level=1)
        elif stripped.startswith("### "):
            document.add_heading(stripped[4:], level=2)
        elif stripped.startswith("```"):
            # Skip fenced code blocks (the one ASCII architecture sketch in
            # section 2) -- rendered as a monospace paragraph instead.
            i += 1
            block_lines = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block_lines.append(lines[i])
                i += 1
            paragraph = document.add_paragraph("\n".join(block_lines))
            paragraph.style = document.styles["Normal"]
            for run in paragraph.runs:
                run.font.name = "Consolas"
        elif _is_table_line(line):
            table_lines = []
            while i < len(lines) and _is_table_line(lines[i]):
                table_lines.append(lines[i])
                i += 1
            _add_table(document, table_lines)
            continue
        elif stripped.startswith(("- ", "* ")):
            document.add_paragraph(stripped[2:], style="List Bullet")
        elif stripped.startswith(tuple(f"{n}. " for n in range(1, 10))):
            document.add_paragraph(stripped.split(". ", 1)[1], style="List Number")
        elif stripped:
            document.add_paragraph(stripped)

        i += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(output_path)
    return output_path


def main() -> int:
    path = convert()
    print(f"Written to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
