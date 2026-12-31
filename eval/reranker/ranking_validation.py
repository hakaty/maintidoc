"""Measure ranking on a frozen validation-only retrieval plan."""

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import pymupdf
import sqlalchemy as sa
import torch
from llama_index.core.vector_stores.types import FilterOperator, MetadataFilter, MetadataFilters
from sentence_transformers.cross_encoder import CrossEncoder

from app.corpus.manifest import resolve_under, sha256_file
from app.indexing.embedder import unload_query_embedder
from app.rag.retriever import _query_text_store
from eval.reranker.auto_exports import dump
from eval.reranker.dataset_schema import Triplet, fingerprint
from eval.reranker.mine_hard_negatives import TYPES, evidence_key
from eval.reranker.train_reranker import load_allowed_split, load_profile, read_manifest
from eval.reranker.validate_dataset import open_index

TOP_K = 20
PARTITION_PATH = Path("eval/reranker/balance_manifest_v1.json")
PROFILE_PATH = Path("eval/reranker/auto_experiment_profile.json")


def validation_plan(records):
    groups = {}
    for record in records:
        row = Triplet.model_validate(record["triplet"])
        if row.split != "validation":
            raise ValueError("Le plan exige des enregistrements de validation uniquement.")
        group = groups.setdefault(
            row.question,
            {
                "question": row.question,
                "equipment": row.equipment_group_id,
                "family": row.equipment_family,
                "categories": set(),
                "judgments": {},
            },
        )
        group["categories"].add(row.category)
        if row.positive_document_version != row.negative_document_version:
            group["categories"].add("revision")
        origin = (
            "human_export"
            if record.get("human", {}).get("status") == "accepted"
            else "existing_source_verified_triplet"
        )
        for key, grade, text in (
            (row.positive_key, 1, row.positive_text),
            (row.negative_key, 0, row.negative_text),
        ):
            old = group["judgments"].get(key)
            if old and (old["grade"] != grade or old["text_sha"] != fingerprint(text)):
                raise ValueError("Jugements discordants pour une référence de validation.")
            if old is None or origin == "human_export":
                group["judgments"][key] = {
                    "grade": grade,
                    "origin": origin,
                    "text_sha": fingerprint(text),
                }
    return groups


def known_metrics(ranking, judgments):
    positive = {key for key, item in judgments.items() if item["grade"] == 1}
    ranks = [i for i, key in enumerate(ranking, 1) if key in positive]

    def recall(k):
        return sum(pos <= k for pos in ranks) / len(positive)

    def ndcg(k):
        ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(positive)) + 1))
        return sum(1 / math.log2(pos + 1) for pos in ranks if pos <= k) / ideal

    return {
        "recall_at_5": recall(5),
        "recall_at_10": recall(10),
        "recall_at_20": recall(20),
        "mrr_at_10": 1 / ranks[0] if ranks and ranks[0] <= 10 else 0.0,
        "ndcg_at_5": ndcg(5),
        "ndcg_at_10": ndcg(10),
        "first_known_relevant": int(bool(ranks) and ranks[0] == 1),
    }


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def aggregate(rows):
    metrics = list(rows[0]["hybrid"])
    results = {}
    rng = random.Random(20261231)
    for name in metrics:
        left = [row["hybrid"][name] for row in rows]
        right = [row["reranked"][name] for row in rows]
        deltas = [b - a for a, b in zip(left, right, strict=True)]
        ci = [mean(rng.choices(deltas, k=len(deltas))) for _ in range(2000)]
        results[name] = {
            "hybrid": sum(left) if name == "first_known_relevant" else mean(left),
            "reranked": sum(right) if name == "first_known_relevant" else mean(right),
            "questions_improved": sum(delta > 0 for delta in deltas),
            "questions_degraded": sum(delta < 0 for delta in deltas),
            "paired_bootstrap_95_delta_mean": [percentile(ci, 0.025), percentile(ci, 0.975)],
        }
    return results


def verified_candidates(index, equipment, question, judgments, cache):
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="equipment_id", operator=FilterOperator.IN, value=equipment),
        ]
    )
    nodes, scores = _query_text_store(
        question,
        index.text,
        TOP_K,
        "hybrid",
        index.settings,
        list(TYPES),
        metadata_filters=filters,
    )
    if not nodes:
        raise ValueError("La recherche de validation ne renvoie aucun candidat.")
    result = {}
    for node, score in zip(nodes, scores, strict=True):
        meta = node.metadata
        if meta["equipment_id"] not in equipment:
            raise ValueError("Le filtre de validation a échoué.")
        key = evidence_key(meta)
        text = node.get_content()
        source = cache.get(key[:2])
        if (
            not source
            or source["equipment"] != meta["equipment_id"]
            or source["sha256"] != meta["pdf_sha256"]
            or not 1 <= key[2] <= source["pages"]
        ):
            raise ValueError(f"Référence non vérifiée : {key}.")
        judgement = judgments.get(key)
        if judgement and judgement["text_sha"] != fingerprint(text):
            raise ValueError(f"Le passage indexé a changé : {key}.")
        result.setdefault(
            key,
            {
                "source": key,
                "text": text,
                "hybrid_score": float(score),
                "equipment": meta["equipment_id"],
                "kind": meta["content_type"],
                "origin": meta.get("text_origin"),
                "grade": judgement["grade"] if judgement else None,
                "judgment_origin": judgement["origin"] if judgement else "unjudged",
            },
        )
    return list(result.values())[:TOP_K]


def catalog_sources(index, equipment):
    catalog = index.catalog.c.record
    query = sa.select(catalog).where(catalog["spec"]["equipment_id"].astext.in_(equipment))
    sources = {}
    with sa.create_engine(index.url, hide_parameters=True).connect() as connection:
        connection.execute(sa.text("SET TRANSACTION READ ONLY"))
        for row in connection.scalars(query):
            spec = row["spec"]
            path = resolve_under(index.root, f"{row['release']}/source.pdf")
            if not spec["synthetic"] or sha256_file(path) != spec["sha256"]:
                raise ValueError("Une source synthétique de validation a changé.")
            with pymupdf.open(path) as pdf:
                sources[spec["document_id"], spec["document_version"]] = {
                    "pages": len(pdf),
                    "sha256": spec["sha256"],
                    "equipment": spec["equipment_id"],
                }
    if set(item["equipment"] for item in sources.values()) != set(equipment):
        raise ValueError("Couverture documentaire de validation incomplète.")
    return sources


def evaluate(index, profile, plans, equipment, sources):
    candidates_by_question = {}
    try:
        for question, plan in plans.items():
            candidates_by_question[question] = verified_candidates(
                index,
                equipment,
                question,
                plan["judgments"],
                sources,
            )
    finally:
        unload_query_embedder()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA est indisponible pour la mesure demandée.")
    spec = profile["model"]
    torch.cuda.reset_peak_memory_stats()
    model = CrossEncoder(
        spec["id"],
        revision=spec["revision"],
        cache_folder="models",
        device="cuda",
        max_length=spec["max_length"],
        local_files_only=True,
    )
    # Keep the first-use overhead outside all per-query timings.
    first, items = next(iter(candidates_by_question.items()))
    model.predict([(first, items[0]["text"])], show_progress_bar=False)
    torch.cuda.synchronize()
    rows = []
    strata = defaultdict(list)
    for question, plan in plans.items():
        items = candidates_by_question[question]
        torch.cuda.synchronize()
        started = perf_counter()
        scores = model.predict(
            [(question, item["text"]) for item in items],
            batch_size=8,
            show_progress_bar=False,
        ).tolist()
        torch.cuda.synchronize()
        latency_ms = (perf_counter() - started) * 1000
        original = [item["source"] for item in items]
        order = sorted(range(len(items)), key=lambda i: (-scores[i], i))
        reordered = [original[i] for i in order]
        known = plan["judgments"]
        for i, item in enumerate(items):
            item["hybrid_rank"] = i + 1
            item["reranked_rank"] = order.index(i) + 1
            item["reranker_score"] = scores[i]
            del item["text"]
        row = {
            "question": question,
            "equipment": plan["equipment"],
            "family": plan["family"],
            "categories": sorted(plan["categories"]),
            "latency_ms": latency_ms,
            "known_positives": sum(item["grade"] == 1 for item in known.values()),
            "judgment_pool": [{"source": key, **item} for key, item in sorted(known.items())],
            "candidates": items,
            "hybrid": known_metrics(original, known),
            "reranked": known_metrics(reordered, known),
        }
        rows.append(row)
        for tag in {plan["family"], *plan["categories"]}:
            strata[tag].append(row)
    latencies = [row["latency_ms"] for row in rows]
    return {
        "provisional": any(item["grade"] is None for row in rows for item in row["candidates"]),
        "questions": len(rows),
        "metrics": aggregate(rows),
        "coverage": dict(
            Counter(item["judgment_origin"] for row in rows for item in row["candidates"])
        ),
        "known_positive_misses_at_20": sum(row["hybrid"]["recall_at_20"] < 1 for row in rows),
        "known_positive_drop_at_5_after_reranking": sum(
            row["reranked"]["recall_at_5"] < row["hybrid"]["recall_at_5"] for row in rows
        ),
        "latency_ms": {"p50": percentile(latencies, 0.5), "p95": percentile(latencies, 0.95)},
        "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "strata": {
            tag: {
                "n": len(rows),
                "mrr_delta": mean(
                    row["reranked"]["mrr_at_10"] - row["hybrid"]["mrr_at_10"] for row in rows
                ),
            }
            for tag, rows in sorted(strata.items())
        },
        "by_question": rows,
    }


def main():
    parser = argparse.ArgumentParser(description="Nouvelle baseline sur validation isolée.")
    parser.add_argument("--profile", type=Path, default=PROFILE_PATH)
    parser.add_argument("--schema", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = load_profile(args.profile)
    manifest = read_manifest(profile)
    rows = load_allowed_split(profile, manifest, "validation")
    plans = validation_plan(rows)
    partition = json.loads(PARTITION_PATH.read_text(encoding="utf-8"))["partition"]
    equipment = sorted(key for key, split in partition.items() if split == "validation")
    if not plans or any(plan["equipment"] not in equipment for plan in plans.values()):
        raise ValueError("Le plan vise un équipement hors validation.")
    index = open_index(args.schema, args.root)
    sources = catalog_sources(index, equipment)
    args.output.mkdir(parents=True, exist_ok=False)
    plan = {
        "questions": sorted(plans),
        "equipment": equipment,
        "validation_sha256": manifest["files"]["validation.jsonl"],
        "model": profile["model"],
        "k": TOP_K,
        "query_reformulation": False,
        "ranking": "pgvector_hybrid_M10",
        "embedding_model": index.settings.embedding_model,
        "content_types": TYPES,
        "source_metadata": sorted(sources.items()),
        "metrics": [
            "recall_at_5",
            "recall_at_10",
            "recall_at_20",
            "mrr_at_10",
            "ndcg_at_5",
            "ndcg_at_10",
            "first_known_relevant",
        ],
        "judgment_policy": "existing_validation_labels_and_exact_source; unknown_remains_unjudged",
        "metric_scope": "known_judgments_only_positions_preserved",
    }
    dump(args.output / "manifest.json", plan)
    report = evaluate(index, profile, plans, equipment, sources)
    dump(args.output / "ranking.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "by_question"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
