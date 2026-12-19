"""Isolated process for synchronous document and visual retrieval."""

import base64
import hashlib
import json
import sys
from contextlib import redirect_stdout
from io import BytesIO
from pathlib import Path

from PIL import Image


def prepare_image(path: Path) -> str:
    if not path.is_file() or path.stat().st_size > 12 * 1024 * 1024:
        raise ValueError("Image indisponible.")
    with Image.open(path) as original:
        if (
            original.format not in {"JPEG", "PNG", "WEBP"}
            or original.width * original.height > 20_000_000
        ):
            raise ValueError("Format ou dimensions d’image non pris en charge.")
        original.thumbnail((768, 768))
        output = BytesIO()
        original.convert("RGB").save(output, format="JPEG", quality=85)
    return base64.b64encode(output.getvalue()).decode("ascii")


def retrieve_legacy(question: str, image: Path | None) -> list[dict]:
    from app.config import get_settings
    from app.orchestration.contracts import Evidence
    from app.rag.injection import detect_injection
    from app.rag.retriever import retrieve, retrieve_by_image

    settings = get_settings().model_copy(
        update={
            "rag_query_expansion": False,
            "rag_context_budget_tokens": 1300,
        }
    )
    with settings.pdf_path.open("rb") as source:
        fingerprint = hashlib.file_digest(source, "sha256").hexdigest()
    result = retrieve(question, settings=settings, pdf_sha256=fingerprint)
    nodes = result.nodes[:3]
    if image:
        nodes.extend(retrieve_by_image(image, settings=settings, k=1, pdf_sha256=fingerprint))
    distinct = {
        node.node_id: node for node in nodes if node.page and not detect_injection(node.text)
    }
    return [
        Evidence(
            document_id=fingerprint,
            page=node.page,
            element_id=node.node_id,
            content_type=node.content_type,
            image_id=node.image_id,
            text=node.text[:1500],
        ).model_dump()
        for node in distinct.values()
    ]


def main() -> None:
    request = json.load(sys.stdin)
    image = Path(request["image"]) if request["image"] else None
    original_stdout = sys.stdout
    with redirect_stdout(sys.stderr):
        try:
            if request["operation"] == "image":
                result = {"image": prepare_image(image)} if image else {"error": "image_unreadable"}
            elif request["operation"] == "lexical":
                from app.orchestration.lexical import search_lexical

                result = {"sources": search_lexical(request["question"])}
            else:
                result = {"sources": retrieve_legacy(request["question"], image)}
        except Exception:
            result = {
                "error": "image_unreadable"
                if request["operation"] == "image"
                else "retrieval_unavailable"
            }
    original_stdout.write(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
