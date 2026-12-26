"""Collect real M10 hybrid candidates and exclude potential valid answers."""

import random
from collections import Counter
from dataclasses import dataclass

from llama_index.core.vector_stores.types import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)

from app.rag.retriever import _query_text_store
from app.rag.service import detect_injection
from eval.reranker.dataset_schema import Key, contains, words

FETCH_K = 48
NEGATIVES_PER_QUESTION = 9
TYPES = ("text", "table_row", "image_description")


@dataclass(frozen=True)
class Evidence:
    key: Key
    text: str
    equipment: str
    family: str
    kind: str
    origin: str


def evidence_key(meta: dict) -> Key:
    return tuple(meta[field] for field in ("document_id", "document_version", "page", "element_id"))


def similarity(left: str, right: str, width: int = 3) -> float:
    def shingles(text):
        tokens = words(text)
        return set(zip(*(tokens[offset:] for offset in range(width)), strict=False))

    a, b = shingles(left), shingles(right)
    return len(a & b) / len(a | b) if a and b else 0.0


def possible_answer(positive: Evidence, candidate: Evidence, anchors: list[str]) -> bool:
    return (
        positive.key[:2] == candidate.key[:2]
        or any(contains(candidate.text, anchor) for anchor in anchors)
        or similarity(positive.text, candidate.text) >= 0.68
    )


def hybrid_candidates(index, question: str, equipments: list[str]) -> list[tuple[Key, float]]:
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="equipment_id", value=equipments, operator=FilterOperator.IN),
        ]
    )
    nodes, scores = _query_text_store(
        question,
        index.text,
        FETCH_K,
        "hybrid",
        index.settings,
        content_type=list(TYPES),
        metadata_filters=filters,
    )
    return [
        (evidence_key(node.metadata), float(score))
        for node, score in zip(nodes, scores, strict=True)
    ]


def select(
    ranked: list[tuple[Key, float]],
    evidence: dict[Key, Evidence],
    positive: Evidence,
    anchors: list[str],
    equipment: list[str],
    seed: int,
    excluded: Counter,
    possible: set[Key],
    blocked: frozenset[Key] = frozenset(),
) -> list[tuple[Evidence, int]]:
    # Stable ordering for equal scores, independent of PostgreSQL tie ordering.
    rng = random.Random(seed)
    unique = {}
    for key, score in ranked:
        unique[key] = max(score, unique.get(key, float("-inf")))
    candidates = sorted(unique.items())
    rng.shuffle(candidates)
    candidates.sort(key=lambda candidate: candidate[1], reverse=True)
    selected = []
    pages = set()
    for rank, (key, _) in enumerate(candidates, 1):
        candidate = evidence[key]
        if candidate.equipment not in equipment:
            raise ValueError("La récupération a franchi la frontière d’un ensemble.")
        if key in blocked:
            excluded["cross_split_duplicate_passage"] += 1
        elif detect_injection(candidate.text):
            excluded["instruction_in_source"] += 1
        elif key == positive.key:
            excluded["positive_itself"] += 1
        elif possible_answer(positive, candidate, anchors):
            excluded["possible_false_negative"] += 1
            possible.add(key)
        elif key[:3] in pages:
            excluded["same_negative_page"] += 1
        elif len(selected) < NEGATIVES_PER_QUESTION:
            pages.add(key[:3])
            selected.append((candidate, rank))
    return selected
