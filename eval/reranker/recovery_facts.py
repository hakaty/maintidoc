"""Build controlled contrasts whose two answers are printed in synthetic sources."""

import json
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from scripts.generate_corpus import CATALOG

from app.rag.service import detect_injection
from eval.reranker.auto_judge import SourceAudit
from eval.reranker.balance_dataset import CATALOG as EXTENSION
from eval.reranker.balance_dataset import read_extension
from eval.reranker.build_dataset import negative_label
from eval.reranker.dataset_schema import Triplet, contains, triplet_id, words
from eval.reranker.mine_hard_negatives import Evidence, possible_answer, similarity
from eval.reranker.validate_dataset import same_question, shared_passages

FACTS = Path(__file__).with_name("recovery_facts_v1.txt")
ROLES = {
    "manual": "manuel",
    "procedure": "procédure",
    "datasheet": "fiche technique",
    "diagram": "planche",
    "report": "rapport",
    "troubleshooting": "guide de dépannage",
}
CATEGORIES = {
    "code": "alarm",
    "state": "alarm",
    "shape": "figure",
    "visual-count": "figure",
    "location": "figure",
    "flow": "flow",
    "pressure": "pressure",
    "display": "technical",
    "procedure": "procedure",
    "symptom": "symptom",
}
MAX_NEGATIVES = 8
MAX_PUBLISHED_NEGATIVES = 12
SPLIT_ORDER = {"train": 0, "validation": 1, "test": 2}


@dataclass(frozen=True)
class Fact:
    source: Evidence
    slot: str
    answer: str
    question: str
    quote: str
    role: str

    @property
    def scope(self):
        return self.source.equipment, self.source.key[1], self.role


def name(equipment: str) -> str:
    return re.sub(r"(?<=[A-Za-z])(?=\d)", " ", equipment).capitalize()


def prose_quote(pages: str, answer: str) -> str | None:
    paragraphs = re.split(r"(?<=[.!?])\s+|\n{2,}", " ".join(pages.split()))
    matches = [chunk.strip() for chunk in paragraphs if contains(chunk, answer)]
    return matches[0] if len(matches) == 1 else None


def extension_slot(category: str, answer: str) -> str:
    text = " ".join(words(answer))
    if category == "alarm":
        return "code"
    if category in {"pressure", "flow", "symptom"}:
        return category
    if category == "figure":
        return (
            "visual-count" if words(answer)[0] in {"deux", "trois", "quatre", "cinq"} else "shape"
        )
    if category == "technical":
        if any(contains(text, token) for token in ("cases", "témoins", "repères", "annotations")):
            return "visual-count"
        return "display"
    if any(contains(text, token) for token in ("vue", "vignette", "repère", "prise", "lettre")):
        return "reference"
    if contains(text, "groupe"):
        return "actor"
    if category == "procedure":
        return "procedure"
    return "archive"


def fact_inputs():
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    extension = read_extension(EXTENSION)
    roles = {
        (row["document_id"], row["document_version"]): row["document_type"] for row in catalog
    } | {(row["id"], "v1"): row["kind"] for row in extension}
    doc = None
    entries = []
    for raw in FACTS.read_text(encoding="utf-8-sig").splitlines():
        if not raw or raw.startswith("#"):
            continue
        if raw.startswith("@ "):
            doc = tuple(raw[2:].split("|"))
        else:
            slot, answer, question = raw.split("|", 2)
            entries.append((doc, slot, answer, question, ""))
    for item in extension:
        doc = (item["id"], "v1")
        for category, answer, question, quote in item["facts"]:
            entries.append((doc, extension_slot(category, answer), answer, question, quote))
    for item in catalog:
        doc = (item["document_id"], item["document_version"])
        question = f"Quelle valeur la fiche associe-t-elle à l’entrée « {item['key']} » ?"
        quote = f"{item['key']}||{item['value']}"
        entries.append((doc, f"table:{item['document_type']}", item["value"], question, quote))
    return entries, roles


def build_facts(audit: SourceAudit, entries, roles: dict):
    eligible = defaultdict(list)
    quarantined = shared_passages(audit.corpus)
    for key, evidence in audit.corpus.evidence.items():
        if key not in quarantined and key[2] == 1 and not detect_injection(evidence.text):
            eligible[key[:2], evidence.kind].append(evidence)
    facts = []
    unresolved = []
    for edition, slot, answer, raw_question, excerpt in entries:
        kind = "table_row" if slot.startswith("table:") else "text"
        matches = [
            item
            for item in eligible[edition, kind]
            if contains(item.text, answer)
            and audit.verified(item)
            and contains(audit.page(item), answer)
        ]
        if len(matches) == 1:
            item = matches[0]
            if excerpt and not (
                contains(item.text, excerpt) and contains(audit.page(item), excerpt)
            ):
                unresolved.append((edition, slot, answer))
                continue
            quote = excerpt or prose_quote(audit.page(item), answer)
            if quote and contains(item.text, quote) and not detect_injection(quote):
                role = roles[edition]
                model = name(item.equipment)
                # Scope is documentary metadata; keep the natural question as authored.
                question = f"{model} ({ROLES[role]}, édition {edition[1]}) : {raw_question}"
                facts.append(Fact(item, slot, answer, question, quote, role))
                continue
        unresolved.append((edition, slot, answer))
    return facts, unresolved


def distinguishable(positive: Fact, candidate: Fact, audit: SourceAudit) -> bool:
    p, n = positive.source, candidate.source
    return bool(
        audit.corpus.split(p.key) == audit.corpus.split(n.key)
        and positive.slot == candidate.slot
        and positive.scope != candidate.scope
        and (
            p.family == n.family
            or positive.role == candidate.role
            or similarity(positive.quote, candidate.quote, width=1) >= 0.20
        )
        and not contains(candidate.answer, positive.answer)
        and not contains(positive.answer, candidate.answer)
        and not possible_answer(p, n, [positive.answer])
        and not contains(audit.page(n), positive.answer)
    )


def contrast(positive: Fact, negative: Fact, rank: int, audit: SourceAudit) -> Triplet:
    p, n = positive.source, negative.source
    label, _ = negative_label(p, n)
    return Triplet(
        triplet_id=triplet_id(positive.question, p.key, n.key),
        question=positive.question,
        positive_text=p.text,
        positive_document_id=p.key[0],
        positive_document_version=p.key[1],
        positive_page=p.key[2],
        positive_element_id=p.key[3],
        negative_text=n.text,
        negative_document_id=n.key[0],
        negative_document_version=n.key[1],
        negative_page=n.key[2],
        negative_element_id=n.key[3],
        equipment_family=p.family,
        equipment_group_id=p.equipment,
        category="table"
        if positive.slot.startswith("table:")
        else CATEGORIES.get(
            positive.slot,
            "documentation",
        ),
        negative_type=label,
        negative_reason="Même type de fait, valeur et périmètre attestés distincts.",
        split=audit.corpus.split(p.key),
        annotation_method="source_fact_contrast",
        answer_anchors=[positive.answer],
        negative_rank=rank,
    )


def fact_proof(fact: Fact, audit: SourceAudit) -> dict:
    return {
        "reference": list(fact.source.key),
        "quote": fact.quote,
        "answer": fact.answer,
        "pdf_sha256": audit.corpus.hashes[fact.source.key[:2]],
        "slot": fact.slot,
        "scope": list(fact.scope),
    }


def same_answer(left: str, right: str) -> bool:
    lengths = (len(words(left)), len(words(right)))
    return bool(
        min(lengths)
        and min(lengths) * 2 >= max(lengths)
        and (contains(left, right) or contains(right, left))
    )


def pairs(
    facts, preserved, historic_questions, audit, *, blocked_ids=(), max_negatives=MAX_NEGATIVES
):
    historic_questions = list(historic_questions)
    questions = list(
        dict.fromkeys(
            [row.question for row in preserved] + list(historic_questions),
        )
    )
    old_by_edition = defaultdict(list)
    scoped_questions = {}
    used_pages = defaultdict(set)
    for row in preserved:
        old_by_edition[row.positive_key[:2]].extend(row.answer_anchors)
        used_pages[row.question, row.positive_key].add(row.negative_key[:3])
        if "".join(words(row.equipment_group_id)) in "".join(words(row.question)):
            scoped_questions[row.positive_key, row.question] = row.question
    by_slot = defaultdict(list)
    for fact in facts:
        by_slot[audit.corpus.split(fact.source.key), fact.slot].append(fact)
    result = []
    accepted_answers = defaultdict(list)
    for split, slot in sorted(by_slot, key=lambda key: (SPLIT_ORDER[key[0]], key[1])):
        group = by_slot[split, slot]
        for fact in group:
            edition = fact.source.key[:2]
            if any(same_answer(fact.answer, answer) for answer in accepted_answers[edition]):
                continue
            reused = scoped_questions.get((fact.source.key, fact.question.split(" : ", 1)[1]))
            seen_answer = any(same_answer(fact.answer, value) for value in old_by_edition[edition])
            if seen_answer and not reused:
                continue
            if reused:
                fact = replace(fact, question=reused)
            if any(
                same_question(question, fact.question) for question in historic_questions
            ) or any(
                (not reused or question != reused) and same_question(question, fact.question)
                for question in questions
            ):
                continue
            options = [other for other in group if distinguishable(fact, other, audit)]
            options.sort(
                key=lambda other: (
                    fact.source.family != other.source.family,
                    fact.role != other.role,
                    -similarity(fact.quote, other.quote, width=1),
                    other.source.key,
                )
            )
            occupied = used_pages[fact.question, fact.source.key]
            chosen = set()
            used_values = set()
            budget = min(max_negatives, MAX_PUBLISHED_NEGATIVES - len(occupied))
            if budget <= 0:
                continue
            for option in options:
                page = option.source.key[:3]
                value = words(option.answer)
                if page in occupied or page in chosen or value in used_values:
                    continue
                row = contrast(fact, option, len(chosen) + 1, audit)
                if row.triplet_id in blocked_ids or audit.check(row):
                    continue
                result.append((row, fact_proof(fact, audit), fact_proof(option, audit)))
                chosen.add(page)
                used_values.add(value)
                if len(chosen) == budget:
                    break
            if chosen:
                accepted_answers[edition].append(fact.answer)
                questions.append(fact.question)
    return result
