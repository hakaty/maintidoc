"""Merge deterministic and semantic checks without changing original labels."""

from collections import Counter
from dataclasses import dataclass

from eval.reranker.auto_judge import Judgment, SourceAudit
from eval.reranker.build_dataset import negative_label
from eval.reranker.dataset_schema import Triplet, contains, triplet_id
from eval.reranker.mine_hard_negatives import Evidence, possible_answer
from eval.reranker.review_dataset import coverage_key
from eval.reranker.review_store import review_groups

ACCEPTED = "AUTO_ACCEPTED"
REJECTED = "AUTO_REJECTED"
CORRECT = "NEEDS_CORRECTION"
UNCERTAIN = "UNCERTAIN"

ISSUES = {
    "reference": "Référence ou équipement incohérent avec l’index isolé.",
    "instruction": "Instruction détectée dans le passage source.",
    "answer": "Indice de réponse absent du positif ou de la page PDF.",
    "source": "L’extrait n’a pas pu être rattaché exactement à la source PDF.",
    "false_negative": "Le négatif contient une preuve possible de la réponse.",
}
NEGATIVE_REASONS = {
    "E": "Négatif trop éloigné du sujet ou du modèle.",
    "F": "Négatif susceptible de soutenir la réponse.",
    "C": "Contradiction documentaire non résolue.",
    "U": "Pertinence du négatif indéterminée.",
}


@dataclass(frozen=True)
class Assessment:
    status: str
    reason: str


def semantic_pass(row: Triplet, judgment: Judgment | None, audit: SourceAudit) -> bool:
    return bool(
        judgment
        and judgment.positive == "P"
        and judgment.negative == "H"
        and audit.quote_supported(row, judgment.quote)
    )


def assess(
    row: Triplet,
    issue: str | None,
    primary: Judgment | None,
    challenge: Judgment | None,
    audit: SourceAudit,
    *,
    second_required: bool,
) -> Assessment:
    if issue:
        return Assessment(REJECTED if issue == "instruction" else CORRECT, ISSUES[issue])
    if primary is None or (second_required and challenge is None):
        return Assessment(UNCERTAIN, "Sortie structurée manquante pour une vérification requise.")
    if challenge and (primary.positive, primary.negative) != (
        challenge.positive,
        challenge.negative,
    ):
        return Assessment(UNCERTAIN, "Désaccord entre l’analyse et la contre-expertise.")
    if primary.positive == "U" or primary.negative in {"U", "C"}:
        return Assessment(UNCERTAIN, NEGATIVE_REASONS.get(primary.negative, "Question ambiguë."))
    if primary.positive == "A":
        return Assessment(CORRECT, "Les analyses ne retrouvent pas de réponse exploitable.")
    if primary.negative == "F":
        return Assessment(CORRECT, NEGATIVE_REASONS["F"])
    if primary.negative == "E":
        return Assessment(REJECTED, NEGATIVE_REASONS["E"])
    if not semantic_pass(row, primary, audit) or (
        challenge is not None and not semantic_pass(row, challenge, audit)
    ):
        return Assessment(UNCERTAIN, "Citation ou indice impossible à confirmer dans le PDF.")
    return Assessment(
        ACCEPTED,
        f"Réponse sourcée « {primary.quote} ». Négatif proche sans preuve de la réponse.",
    )


def replace_negative(
    row: Triplet,
    item: Evidence,
    rank: int,
    audit: SourceAudit,
    blocked: set,
) -> Triplet | None:
    data = audit.corpus
    if (
        row.split == "test"
        or item.key in blocked
        or data.partition.get(item.equipment) != row.split
        or item.key not in data.evidence
        or item != data.evidence[item.key]
    ):
        return None
    positive = data.evidence[row.positive_key]
    label, reason = negative_label(positive, item)
    doc, version, page, element = item.key
    # Revalidate instead of relying on Pydantic's unchecked model_copy update.
    payload = row.model_dump() | {
        "triplet_id": triplet_id(row.question, row.positive_key, item.key),
        "negative_text": item.text,
        "negative_document_id": doc,
        "negative_document_version": version,
        "negative_page": page,
        "negative_element_id": element,
        "negative_rank": rank,
        "negative_type": label,
        "negative_reason": reason,
    }
    if possible_answer(positive, item, row.answer_anchors):
        return None
    candidate = Triplet.model_validate(payload)
    return None if audit.check(candidate) else candidate


def replace_positive(
    row: Triplet, item: Evidence, audit: SourceAudit, blocked: set
) -> Triplet | None:
    corpus = audit.corpus
    if (
        row.split == "test"
        or item.key in blocked
        or item.key == row.positive_key
        or item.key[:2] != row.positive_key[:2]
        or item.equipment != row.equipment_group_id
        or corpus.evidence.get(item.key) != item
        or not any(
            contains(item.text, anchor) and contains(audit.page(item), anchor)
            for anchor in row.answer_anchors
        )
    ):
        return None
    negative = corpus.evidence[row.negative_key]
    label, reason = negative_label(item, negative)
    payload = row.model_dump() | {
        "triplet_id": triplet_id(row.question, item.key, row.negative_key),
        "positive_document_id": item.key[0],
        "positive_document_version": item.key[1],
        "positive_page": item.key[2],
        "positive_element_id": item.key[3],
        "positive_text": item.text,
        "negative_type": label,
        "negative_reason": reason,
    }
    if possible_answer(item, negative, row.answer_anchors):
        return None
    candidate = Triplet.model_validate(payload)
    return None if audit.check(candidate) else candidate


def alternatives(
    originals,
    assessments,
    primary,
    human,
    audit,
    blocked,
    fetch,
    *,
    per_question=6,
):
    occupied = {(row.question, row.positive_key, row.negative_key[:3]) for row in originals}
    origins = {}
    candidates = []
    for group in review_groups(originals).values():
        first = group[0]
        if first.split == "test":
            continue
        positive_parents = [
            row
            for row in group
            if row.triplet_id not in human
            and (vote := primary.get(row.triplet_id))
            and vote.positive != "P"
        ]
        repaired_parents = set()
        for parent in positive_parents:
            for item in audit.corpus.evidence.values():
                candidate = replace_positive(parent, item, audit, blocked)
                if candidate is None:
                    continue
                pair = (parent.question, candidate.positive_key, parent.negative_key[:3])
                if pair in occupied:
                    continue
                occupied.add(pair)
                candidates.append(candidate)
                origins[candidate.triplet_id] = parent.triplet_id
                repaired_parents.add(parent.triplet_id)
                break
            if len(repaired_parents) >= per_question:
                break
        parents = [
            row
            for row in group
            if assessments[row.triplet_id].status != ACCEPTED
            and row.triplet_id not in human
            and (vote := primary.get(row.triplet_id))
            and vote.positive == "P"
            and audit.quote_supported(row, vote.quote)
        ]
        remaining = per_question - len(repaired_parents)
        if not parents or remaining <= 0:
            continue
        first = parents[0]
        selections = 0
        for rank, key in enumerate(fetch(first), 1):
            key = tuple(key)
            pair = (first.question, first.positive_key, key[:3])
            item = audit.corpus.evidence.get(key)
            if pair in occupied or item is None:
                continue
            if candidate := replace_negative(first, item, rank, audit, blocked):
                occupied.add(pair)
                candidates.append(candidate)
                origins[candidate.triplet_id] = parents[selections].triplet_id
                selections += 1
                if selections >= min(len(parents), remaining):
                    break
    return candidates, origins


def record(row, result, audit, primary, second, human, *, replaces=None) -> dict:
    reviewers = human.get(row.triplet_id, {})
    inputs = {
        side: list(key)
        for side, key in (
            ("positive", row.positive_key),
            ("negative", row.negative_key),
        )
    }
    return {
        "triplet": row.model_dump(mode="json"),
        "automatic": {
            "status": result.status,
            "reason": result.reason,
            "references": inputs,
            "deterministic": audit.check(row) or "verified",
            "primary": primary.model_dump() if primary else None,
            "challenge": second.model_dump() if second else None,
            "replaces": replaces,
        },
        "human": {
            "status": reviewers.get("decision", "pending"),
            "provenance": "sqlite_snapshot" if reviewers else None,
        },
    }


def readiness(originals: list[Triplet], accepted: list[Triplet], validated: dict) -> dict:
    coverage = {coverage_key(row) for row in accepted}
    absent = sorted({coverage_key(row) for row in originals} - coverage)
    by_split = dict(Counter(row.split for row in accepted))
    technical = (
        800 <= len(accepted) <= 1500
        and set(by_split) == {"train", "validation", "test"}
        and not absent
        and validated.get("validated") == len(accepted)
        and not any(validated.get("checks", {"missing": 1}).values())
    )
    return {
        "technical_experimental_ready": technical,
        "triplets": len(accepted),
        "by_split": by_split,
        "by_split_percent": {
            split: round(count / len(accepted) * 100, 2) for split, count in by_split.items()
        },
        "by_family": dict(Counter(row.equipment_family for row in accepted)),
        "by_equipment": dict(Counter(row.equipment_group_id for row in accepted)),
        "questions": len({row.question for row in accepted}),
        "hard_negatives_semantic": len(accepted),
        "uncovered_split_family_equipment": absent,
        "checks": validated,
        "training_started": False,
    }
