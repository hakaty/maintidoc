"""Pre-demo warm-up: loads BGE-M3, MobileCLIP and the Ollama LLM, then asks
one real question -- so the FIRST question asked live during the demo is
fast (the real first-call cost, model loading, is paid here instead).

Usage: python -m scripts.demo_warmup
"""

import time

from app.config import get_settings
from app.rag.retriever import retrieve_by_image
from app.rag.service import answer as rag_answer

WARMUP_QUESTION = "Quelle classe de résistance à la compression le béton doit-il avoir ?"
WARMUP_IMAGE = "data/test_photos/images.jpg"


def main() -> int:
    settings = get_settings()

    print("Préchauffage BGE-M3 + LLM (question texte)...")
    t0 = time.time()
    result = rag_answer(WARMUP_QUESTION, settings=settings)
    print(f"  -> {round(time.time() - t0, 1)} s, refused={result.refused}, error={result.error}")

    from pathlib import Path

    image_path = Path(WARMUP_IMAGE)
    if image_path.is_file():
        print("Préchauffage MobileCLIP (recherche par image)...")
        t0 = time.time()
        retrieve_by_image(image_path, k=3, settings=settings)
        print(f"  -> {round(time.time() - t0, 1)} s")
    else:
        print(f"  (image de préchauffage absente : {image_path}, étape ignorée)")

    print("Préchauffage terminé -- la première question posée en direct sera rapide.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
