"""Evaluate a CrossEncoder reranker on the validation split only.

Never touches the test split (reuses train_reranker's refusal). Reports
MRR@10, nDCG@5 and the share of (positive, negative) pairs ranked
correctly, split separately for prefixed ("Équipement (rôle, édition) : ...")
and natural questions, because the two are not comparable: the prefix is a
documentary shortcut studied separately in E3.2-CORRECTIONS/E3.5.
"""

import argparse
import json
import math
import re
from pathlib import Path

from eval.reranker.train_reranker import load_split

PREFIX = re.compile(r"^.+? \(.+?, édition v\d+\) : .+$")


def group_by_question(rows: list[dict]) -> dict[str, dict]:
    groups: dict[str, dict] = {}
    for row in rows:
        triplet = row["triplet"]
        question = triplet["question"]
        group = groups.setdefault(question, {"positive": triplet["positive_text"], "negatives": []})
        group["negatives"].append(triplet["negative_text"])
    return groups


def rank_of_positive(scores: list[float]) -> int:
    """1-indexed rank of the positive (index 0), ties broken pessimistically."""
    positive_score = scores[0]
    better_or_equal = sum(1 for s in scores[1:] if s >= positive_score)
    return 1 + better_or_equal


def mrr_at_k(rank: int, k: int) -> float:
    return 1.0 / rank if rank <= k else 0.0


def ndcg_at_k(rank: int, k: int) -> float:
    return 1.0 / math.log2(rank + 1) if rank <= k else 0.0


def evaluate(model, groups: dict[str, dict]) -> dict:
    per_question = []
    pair_correct = 0
    pair_total = 0
    for question, group in groups.items():
        candidates = [group["positive"], *group["negatives"]]
        scores = model.predict([(question, c) for c in candidates]).tolist()
        rank = rank_of_positive(scores)
        per_question.append({"question": question, "rank": rank, "n_candidates": len(candidates)})
        positive_score = scores[0]
        for negative_score in scores[1:]:
            pair_total += 1
            if positive_score > negative_score:
                pair_correct += 1
    if not per_question:
        return {"questions": 0}
    return {
        "questions": len(per_question),
        "mrr_at_10": sum(mrr_at_k(q["rank"], 10) for q in per_question) / len(per_question),
        "ndcg_at_5": sum(ndcg_at_k(q["rank"], 5) for q in per_question) / len(per_question),
        "pairwise_accuracy": pair_correct / pair_total if pair_total else None,
        "pairs": pair_total,
    }


def split_prefixed(groups: dict[str, dict]) -> tuple[dict, dict]:
    prefixed = {q: g for q, g in groups.items() if PREFIX.match(q)}
    natural = {q: g for q, g in groups.items() if not PREFIX.match(q)}
    return prefixed, natural


def main() -> dict:
    parser = argparse.ArgumentParser(description="Évaluation du reranker sur la validation seule.")
    parser.add_argument(
        "--profile", type=Path, default=Path("eval/reranker/auto_experiment_profile.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    dataset = profile["dataset"]
    manifest = json.loads(Path(dataset["manifest"]).read_text(encoding="utf-8"))
    validation_rows = load_split(
        Path(dataset["validation"]), expected_sha256=manifest["files"]["validation.jsonl"]
    )

    from sentence_transformers.cross_encoder import CrossEncoder

    model = CrossEncoder(
        profile["model"]["id"],
        revision=profile["model"]["revision"],
        cache_folder="models",
        max_length=profile["model"]["max_length"],
        device=args.device,
    )

    groups = group_by_question(validation_rows)
    prefixed, natural = split_prefixed(groups)

    report = {
        "model_id": profile["model"]["id"],
        "model_revision": profile["model"]["revision"],
        "validation_triplets": len(validation_rows),
        "validation_questions": len(groups),
        "note": (
            f"{len(groups)} questions distinctes limitent la portée de ces résultats : "
            "les intervalles de confiance ne sont pas calculés, un faible nombre de "
            "questions rend chaque mesure sensible à un seul changement de rang."
        ),
        "overall": evaluate(model, groups),
        "prefixed_questions": evaluate(model, prefixed),
        "natural_questions": evaluate(model, natural),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
