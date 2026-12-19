"""Measure French visual retrieval against an annotated corpus subset."""

import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter

from app.config import get_settings
from app.corpus.index import CorpusIndex, SearchScope
from app.corpus.search import search_text, search_visual_vector
from app.images.clip_encoder import ClipEncoder
from app.indexing.embedder import get_query_embedder, unload_query_embedder

GOLD = Path("eval/corpus_visual_v1.json")
K = 5


def _rss_mb() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / (1024**2)


def _evaluate(cases: list[dict], search, query_field: str) -> dict:
    rows = []
    for case in cases:
        start = perf_counter()
        results = search(case[query_field])
        elapsed = (perf_counter() - start) * 1000
        rank = next(
            (
                number
                for number, node in enumerate(results, start=1)
                if (node.document_id, node.document_version, node.page)
                == (case["document_id"], case["document_version"], case["page"])
            ),
            None,
        )
        rows.append(
            {
                "query": case[query_field],
                "expected": case["document_id"],
                "rank": rank,
                "latency_ms": round(elapsed, 1),
                "top_document": results[0].document_id if results else None,
            }
        )
    return {
        "hit_at_5": sum(row["rank"] is not None for row in rows) / len(rows),
        "mrr_at_5": sum(1 / row["rank"] for row in rows if row["rank"]) / len(rows),
        "median_ms": statistics.median(row["latency_ms"] for row in rows),
        "rows": rows,
    }


def run(index: CorpusIndex, cases: list[dict]) -> dict:
    query_settings = index.settings
    clip = ClipEncoder(query_settings)
    try:
        start = perf_counter()
        _ = clip.embedding_dim
        clip_load = round(perf_counter() - start, 2)
        scope = SearchScope()

        def clip_search(query):
            vector = clip.encode_texts([query])[0].tolist()
            return search_visual_vector(index, vector, scope, k=K)

        direct = _evaluate(cases, clip_search, "french")
        translated = _evaluate(cases, clip_search, "english")
        clip_rss = _rss_mb()
    finally:
        clip.unload()
    try:
        start = perf_counter()
        _ = get_query_embedder(query_settings).embedding_dim
        bge_load = round(perf_counter() - start, 2)
        captions = _evaluate(
            cases,
            lambda query: search_text(index, query, scope, k=K, content_type="image_description"),
            "french",
        )
        bge_rss = _rss_mb()
    finally:
        unload_query_embedder()
    return {
        "scope": index.schema,
        "documents": len(index.records()),
        "cases": len(cases),
        "device": query_settings.device,
        "clip_load_seconds": clip_load,
        "bge_load_seconds": bge_load,
        "clip_process_rss_mb": clip_rss,
        "bge_process_rss_mb": bge_rss,
        "clip_french": direct,
        "clip_english_reference": translated,
        "bge_french_captions": captions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark visuel français du corpus M10.")
    parser.add_argument("--schema", default="maintidoc_corpus")
    parser.add_argument("--root", type=Path, default=Path("data/corpus/runtime/maintidoc_corpus"))
    parser.add_argument("--gold", type=Path, default=GOLD)
    args = parser.parse_args()
    settings = get_settings().model_copy(
        update={
            "device": "cpu",
            "embed_query_device": "cpu",
            "rag_min_score": 0,
            "rag_query_expansion": False,
        }
    )
    index = CorpusIndex(settings, args.schema, args.root)
    cases = json.loads(args.gold.read_text(encoding="utf-8"))
    print(json.dumps(run(index, cases), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
