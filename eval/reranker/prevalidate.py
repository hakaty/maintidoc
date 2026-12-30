"""Local, deterministic recommendations kept outside the human review journal."""

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.rag.service import detect_injection
from eval.reranker.dataset_schema import Triplet, contains, read_jsonl, words
from eval.reranker.mine_hard_negatives import possible_answer, similarity
from eval.reranker.review_dataset import coverage_key, require_training_ready, spreadsheet_cell
from eval.reranker.review_store import ReviewStore, dataset_identity, review_groups
from eval.reranker.validate_dataset import (
    CorpusData,
    index_arguments,
    load_review_corpus,
    lot_arguments,
    source_page,
    validate,
)

ACCEPT = "RECOMMENDED_ACCEPT"
REJECT = "RECOMMENDED_REJECT"
UNCERTAIN = "NEEDS_REVIEW"
LABELS = {ACCEPT: "À accepter", REJECT: "À refuser", UNCERTAIN: "À examiner"}
STOP_WORDS = set(
    words(
        "quelle quel quelles quels comment combien dans pour lorsque selon entre avec "
        "cette est sont une des les sur par que qui aux après avant sous dont cela être "
        "peut doit faut on du la le de un"
    )
)


class Recommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    triplet_id: str
    digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    recommendation: Literal["RECOMMENDED_ACCEPT", "RECOMMENDED_REJECT", "NEEDS_REVIEW"]
    reason: str
    negative_equipment: str
    difficulty: Literal["strong", "moderate", "weak", "unknown"]
    method: Literal["source-rules-v1"] = "source-rules-v1"


def recommend(row: Triplet, corpus: CorpusData, pages: dict) -> Recommendation:
    positive = corpus.evidence.get(row.positive_key)
    negative = corpus.evidence.get(row.negative_key)
    equipment = negative.equipment if negative else ""
    result = {
        "triplet_id": row.triplet_id,
        "digest": row.review_digest,
        "negative_equipment": equipment,
    }

    def verdict(label, reason, difficulty="unknown"):
        return Recommendation(**result, recommendation=label, reason=reason, difficulty=difficulty)

    if (
        positive is None
        or negative is None
        or (positive.text, negative.text) != (row.positive_text, row.negative_text)
        or not all(item.key[:2] in corpus.pdfs for item in (positive, negative))
        or any(corpus.partition.get(item.equipment) != row.split for item in (positive, negative))
        or (positive.equipment, positive.family) != (row.equipment_group_id, row.equipment_family)
    ):
        return verdict(REJECT, "Référence, texte indexé ou appartenance à l’ensemble incohérents.")
    page_key = (positive.key[:3], positive.origin)
    if page_key not in pages:
        pages[page_key] = source_page(
            corpus.pdfs[positive.key[:2]], positive.key[2], positive.origin
        )
    anchors = [anchor for anchor in row.answer_anchors if contains(positive.text, anchor)]
    verified = [anchor for anchor in anchors if contains(pages[page_key], anchor)]
    if not verified:
        return verdict(REJECT, "Aucun indice de réponse commun au positif et à sa page PDF.")
    if detect_injection(positive.text) or detect_injection(negative.text):
        return verdict(REJECT, "Instruction détectée dans un passage.")
    topic = set(words(row.question)) - STOP_WORDS
    topic_overlap = sorted(topic & set(words(negative.text)))
    rank = row.negative_rank
    difficulty = "strong" if rank <= 10 else "moderate" if rank <= 20 or topic_overlap else "weak"
    proof = f"Indice « {verified[0]} » vérifié dans le PDF."
    if possible_answer(positive, negative, row.answer_anchors):
        return verdict(UNCERTAIN, f"{proof} Le négatif peut corroborer la réponse.", difficulty)
    if positive.key[0] == negative.key[0]:
        return verdict(
            UNCERTAIN,
            f"{proof} Éditions {positive.key[1]} et {negative.key[1]} à comparer.",
            difficulty,
        )
    match = " ".join(words(positive.equipment))
    model_tokens = " ".join(words(row.question)).replace(" ", "")
    model_named = match.replace(" ", "") in model_tokens
    overlap = similarity(positive.text, negative.text, width=2)
    if (
        overlap >= 0.35
        or (positive.equipment == negative.equipment and len(topic_overlap) >= 2)
        or (not model_named and len(topic_overlap) >= 3)
        or (row.category in {"revision", "ocr"} and not model_named)
    ):
        return verdict(
            UNCERTAIN,
            f"{proof} Modèle, révision ou sujet proches à examiner (rang {rank}).",
            difficulty,
        )
    if difficulty == "weak":
        return verdict(
            REJECT, f"{proof} Aucun terme de sujet dans le négatif, rang {rank}.", difficulty
        )
    return verdict(
        ACCEPT,
        f"{proof} Aucun indice dans le négatif {negative.equipment} "
        f"{negative.key[1]} (rang {rank}).",
        difficulty,
    )


def recommendation_jsonl(items: dict[str, Recommendation]) -> str:
    return "".join(item.model_dump_json() + "\n" for item in items.values())


def read_recommendations(path: Path, digests: dict[str, str]) -> dict[str, Recommendation]:
    items = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        item = Recommendation.model_validate_json(line)
        if digests.get(item.triplet_id) != item.digest or item.triplet_id in items:
            raise ValueError("Recommandation dupliquée ou liée à un autre contenu.")
        items[item.triplet_id] = item
    if set(items) != set(digests):
        raise ValueError("Les recommandations ne couvrent pas le lot.")
    return items


def recommendation_csv(items: dict[str, Recommendation]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(Recommendation.model_fields))
    writer.writeheader()
    for item in items.values():
        writer.writerow({key: spreadsheet_cell(value) for key, value in item.model_dump().items()})
    return output.getvalue().encode("utf-8-sig")


def statistics(rows, items, decisions) -> dict:
    coverage = {}
    status = Counter()
    for row in rows:
        split, family, equipment = coverage_key(row)
        counts = (
            coverage.setdefault(split, {}).setdefault(family, {}).setdefault(equipment, Counter())
        )
        decision = decisions.get(row.triplet_id, {}).get("decision", "pending")
        counts[decision] += 1
        status[decision] += 1
    groups = review_groups(rows)
    return {
        "triplets": len(rows),
        "questions": len({row.question for row in rows}),
        "groups": len(groups),
        "groups_remaining": sum(
            any(
                decisions.get(row.triplet_id, {}).get("decision") not in {"accepted", "rejected"}
                for row in group
            )
            for group in groups.values()
        ),
        "analyzed": len(items),
        "recommendations": dict(Counter(item.recommendation for item in items.values())),
        "difficulty": dict(Counter(item.difficulty for item in items.values())),
        "human": {
            key: status[key] for key in ("accepted", "rejected", "needs_correction", "pending")
        },
        "remaining_before_800": max(0, 800 - status["accepted"]),
        "coverage": coverage,
        "lost_coverage": [
            [split, family, equipment]
            for split, families in coverage.items()
            for family, equipments in families.items()
            for equipment, counts in equipments.items()
            if not any(counts[key] for key in ("accepted", "pending", "needs_correction"))
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prévalidation locale et contrôle du journal humain."
    )
    parser.add_argument("command", choices=["analyze", "check-training"])
    parser.add_argument("dataset", type=Path)
    index_arguments(parser)
    lot_arguments(parser)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "analyze" and args.output is None:
        parser.error("--output est requis pour analyze.")
    rows = read_jsonl(args.dataset)
    _, digests = dataset_identity(rows)
    corpus = load_review_corpus(args)
    decisions = ReviewStore(args.state).latest(digests)
    if args.command == "check-training":
        validate(rows, corpus)
        reviewed = [
            row.model_copy(
                update={
                    "annotation_status": decisions.get(row.triplet_id, {}).get(
                        "decision", "pending"
                    )
                }
            )
            for row in rows
        ]
        try:
            count = require_training_ready(reviewed)
        except ValueError as error:
            parser.error(str(error))
        print(f"{count} triplets acceptés. Aucun entraînement lancé.")
        return
    pages = {}
    items = {row.triplet_id: recommend(row, corpus, pages) for row in rows}
    report = statistics(rows, items, decisions)
    report["isolated_index_sha256"] = corpus.index_sha256
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "recommendations.jsonl").write_text(
        recommendation_jsonl(items), encoding="utf-8", newline="\n"
    )
    (args.output / "recommendations.csv").write_bytes(recommendation_csv(items))
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    (args.output / "statistics.json").write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
