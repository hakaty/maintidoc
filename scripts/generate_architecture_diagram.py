"""Generates docs/design/architecture.png: a simple boxes-and-arrows diagram
of the two flows described in the subject (indexing, agent query) -- used
as a figure in docs/NOTE_TECHNIQUE.md. Pure Pillow, no extra dependency.

Usage: python -m scripts.generate_architecture_diagram
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUTPUT_PATH = Path("docs/design/architecture.png")
WIDTH, HEIGHT = 1400, 900
BG = (255, 255, 255)
BOX_FILL = (240, 246, 255)
BOX_BORDER = (30, 60, 110)
TEXT_COLOR = (20, 30, 50)
ARROW_COLOR = (80, 90, 110)
TITLE_COLOR = (15, 27, 45)


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _box(draw: ImageDraw.ImageDraw, xy: tuple, text: str, font: ImageFont.ImageFont) -> None:
    draw.rounded_rectangle(xy, radius=10, fill=BOX_FILL, outline=BOX_BORDER, width=2)
    x0, y0, x1, y1 = xy
    lines = text.split("\n")
    line_height = font.size + 6
    total_h = line_height * len(lines)
    y = y0 + ((y1 - y0) - total_h) / 2
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        draw.text((x0 + ((x1 - x0) - w) / 2, y), line, fill=TEXT_COLOR, font=font)
        y += line_height


def _arrow(draw: ImageDraw.ImageDraw, p0: tuple, p1: tuple) -> None:
    draw.line([p0, p1], fill=ARROW_COLOR, width=3)
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    length = max((dx**2 + dy**2) ** 0.5, 1e-6)
    ux, uy = dx / length, dy / length
    size = 10
    perp = (-uy, ux)
    tip = (x1, y1)
    left = (x1 - ux * size + perp[0] * size * 0.5, y1 - uy * size + perp[1] * size * 0.5)
    right = (x1 - ux * size - perp[0] * size * 0.5, y1 - uy * size - perp[1] * size * 0.5)
    draw.polygon([tip, left, right], fill=ARROW_COLOR)


def build_diagram() -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(img)
    title_font = _font(26)
    section_font = _font(20)
    box_font = _font(16)

    draw.text((40, 20), "MaintiDoc -- Architecture (Partie I)", fill=TITLE_COLOR, font=title_font)

    # --- Indexing flow (top) ---
    draw.text((40, 70), "Indexation", fill=TITLE_COLOR, font=section_font)
    y0, y1 = 110, 190
    boxes_top = [
        (40, "PDF\n(texte, tableaux,\nimages)"),
        (300, "MaintidocPDFReader\n(LlamaIndex BaseReader,\nPyMuPDF à l'intérieur)"),
        (580, "TextNode / ImageNode\n(texte, tableaux, figures)"),
        (860, "Embeddings\nBGE-M3 (texte)\nMobileCLIP (image)"),
        (1140, "PGVector\n(texte + image,\nmétadonnées JSONB)"),
    ]
    box_w = 220
    for x, label in boxes_top:
        _box(draw, (x, y0, x + box_w, y1), label, box_font)
    for (x, _), (x2, _) in zip(boxes_top, boxes_top[1:], strict=False):
        _arrow(draw, (x + box_w, (y0 + y1) // 2), (x2, (y0 + y1) // 2))

    # --- Query flow (bottom) ---
    draw.text(
        (40, 260), "Requête (architecture principale : agent)", fill=TITLE_COLOR, font=section_font
    )
    y0b, y1b = 300, 400
    boxes_bottom = [
        (40, "Streamlit UI\n(question /\nphoto)"),
        (320, "LangChain AGENT\n(create_agent,\nlimite d'outils)"),
        (620, "Outils\nsearch_text /\nsearch_tables /\nsearch_figures / image"),
        (920, "PGVector\n(recherche hybride\nvecteur + texte, RRF)"),
        (1180, "LLM\n(Qwen, Ollama\nou OpenRouter)"),
    ]
    box_w2 = 200
    for x, label in boxes_bottom:
        _box(draw, (x, y0b, x + box_w2, y1b), label, box_font)
    for (x, _), (x2, _) in zip(boxes_bottom, boxes_bottom[1:], strict=False):
        _arrow(draw, (x + box_w2, (y0b + y1b) // 2), (x2, (y0b + y1b) // 2))

    # Loop arrow: agent -> tools -> back to agent (tool-call loop)
    _arrow(draw, (720, y1b), (720, y1b + 40))
    draw.text(
        (740, y1b + 15), "boucle d'outils (jusqu'à 4 appels)", fill=ARROW_COLOR, font=box_font
    )
    _arrow(draw, (620, y1b + 40), (420, y1b + 40))
    _arrow(draw, (420, y1b + 40), (420, y1b))

    # Generator box (shared by Simple and Agent)
    gen_y0, gen_y1 = 470, 560
    _box(
        draw,
        (320, gen_y0, 1380, gen_y1),
        "Générateur partagé (build_prompt / _generate / finalize_answer) -- "
        "vérification des citations [p. N], des nombres, règle de refus, trace\n"
        "(Mode Simple : même générateur, sans boucle d'outils -- "
        "une seule recherche hybride puis une génération.)",
        box_font,
    )
    _arrow(draw, (920, y1b), (920, gen_y0))
    _arrow(draw, (720 + 100, gen_y1), (720 + 100, gen_y1 + 40))
    draw.text(
        (760, gen_y1 + 15),
        "Réponse citée [p. N] -> Streamlit",
        fill=ARROW_COLOR,
        font=box_font,
    )

    footer_font = _font(14)
    draw.text(
        (40, HEIGHT - 40),
        "Généré par scripts/generate_architecture_diagram.py -- "
        "résultats observés, voir docs/NOTE_TECHNIQUE.md",
        fill=(120, 120, 120),
        font=footer_font,
    )
    return img


def main() -> int:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    build_diagram().save(OUTPUT_PATH)
    print(f"Written to {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
