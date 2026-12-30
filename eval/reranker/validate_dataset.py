"""Verify provenance and split isolation against the existing M10 index."""

import argparse
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf
import sqlalchemy as sa
import yaml
from llama_index.core.vector_stores.utils import metadata_dict_to_node

from app.config import get_settings
from app.corpus.index import CorpusIndex
from app.corpus.manifest import load_manifest, resolve_under, sha256_file
from app.ingestion.ocr import OCRSettings, bounded_dpi, needs_ocr
from app.rag.service import detect_injection
from eval.reranker.dataset_schema import Key, Triplet, contains, fingerprint, read_jsonl, words
from eval.reranker.dataset_schema import triplet_id as make_id
from eval.reranker.mine_hard_negatives import (
    TYPES,
    Evidence,
    evidence_key,
    possible_answer,
    similarity,
)
from eval.run_corpus_ranking import GOLD, MANIFEST, text_sha256

REFERENCE = Path("eval/corpus_ranking_baseline_v1.json")
E31_SHA = "19663ae8b72c2c0df118eabc8aaa3fbf30df9264cda6733d97d7a53428bf324f"


def frozen_partition() -> dict[str, str]:
    if text_sha256(GOLD) != E31_SHA:
        raise ValueError("Le jeu E3.1 a changé.")
    gold = yaml.safe_load(GOLD.read_text(encoding="utf-8"))
    return {
        equipment: "train" if group == "train_pool" else group
        for group, equipments in gold["split_equipment"].items()
        for equipment in equipments
    }


@dataclass
class CorpusData:
    evidence: dict[Key, Evidence]
    pdfs: dict[tuple[str, str], Path]
    hashes: dict[tuple[str, str], str]
    partition: dict[str, str]
    index_sha256: str = ""

    def split(self, key: Key) -> str:
        return self.partition[self.evidence[key].equipment]


def open_index(schema: str, root: Path) -> CorpusIndex:
    if not schema.startswith("maintidoc_corpus_eval"):
        raise ValueError("Sélectionner le schéma restauré dédié à l’évaluation.")
    settings = get_settings().model_copy(
        update={
            "device": "cpu",
            "embed_query_device": "cpu",
            "rag_query_expansion": False,
        }
    )
    if not settings.pgvector_hybrid_search:
        raise ValueError("L’index d’évaluation doit utiliser la recherche hybride.")
    return CorpusIndex(settings, schema, root)


def load_corpus(
    index: CorpusIndex,
    *,
    manifest_path: Path = MANIFEST,
    extra_equipment: dict[str, str] | None = None,
) -> CorpusData:
    partition = frozen_partition()
    for equipment, split in (extra_equipment or {}).items():
        if equipment in partition or split not in {"train", "validation"}:
            raise ValueError("Un équipement ajouté doit être inédit et hors du jeu de test.")
        partition[equipment] = split
    manifest = {
        spec.key: spec.model_dump(mode="json") for spec in load_manifest(manifest_path).documents
    }
    evidence = {}
    pdfs = {}
    hashes = {}
    pages = {}
    index_rows = []
    engine = sa.create_engine(index.url, hide_parameters=True)
    try:
        with engine.connect() as conn:
            conn.execute(sa.text("SET TRANSACTION READ ONLY"))
            registry = conn.scalars(sa.select(index.catalog.c.record)).all()
            observed = {}
            for record in registry:
                spec = record["spec"]
                edition = spec["document_id"], spec["document_version"]
                observed[edition] = spec
                source = resolve_under(index.root, f"{record['release']}/source.pdf")
                if not spec["synthetic"] or spec["sha256"] != sha256_file(source):
                    raise ValueError(f"Source invalide ou non synthétique pour {edition}.")
                pdfs[edition], hashes[edition] = source, spec["sha256"]
                with pymupdf.open(source) as pdf:
                    pages[edition] = len(pdf)
            if observed != manifest or set(partition) != {
                s["equipment_id"] for s in observed.values()
            }:
                raise ValueError("L’index et les groupes doivent correspondre au manifeste M10.")
            table = sa.table(
                "data_text",
                sa.column("node_id"),
                sa.column("text"),
                sa.column("metadata_"),
                sa.column("embedding"),
                schema=index.schema,
            )
            query = sa.select(
                table.c.node_id,
                table.c.text,
                table.c.metadata_,
                sa.cast(table.c.embedding, sa.Text).label("vector_text"),
            ).order_by(table.c.node_id)
            for row in conn.execute(query):
                mk = metadata_dict_to_node(row.metadata_, text=row.text).metadata
                if mk["content_type"] not in TYPES:
                    continue
                key = evidence_key(mk)
                spec = observed[key[:2]]
                if (
                    key in evidence
                    or not 1 <= key[2] <= pages[key[:2]]
                    or not words(row.text)
                    or (mk["equipment_id"], mk["equipment_type"])
                    != (spec["equipment_id"], spec["equipment_type"])
                ):
                    raise ValueError(f"Métadonnées d’élément incohérentes pour {key}.")
                evidence[key] = Evidence(
                    key,
                    row.text,
                    spec["equipment_id"],
                    spec["equipment_type"],
                    mk["content_type"],
                    mk.get("text_origin") or "native",
                )
                index_rows.append([key, row.text, row.vector_text])
    finally:
        engine.dispose()
    return CorpusData(evidence, pdfs, hashes, partition, fingerprint(index_rows))


def source_page(path: Path, number: int, origin: str) -> str:
    with pymupdf.open(path) as pdf:
        page = pdf[number - 1]
        if origin != "ocr":
            return page.get_text()
        if not needs_ocr(page):
            raise ValueError("Un passage d’origine OCR pointe vers une page non matricielle.")
        options = OCRSettings(tessdata=os.getenv("CORPUS_TESSDATA"))
        layer = page.get_textpage_ocr(
            language=options.language,
            full=True,
            dpi=bounded_dpi(page, options),
            tessdata=options.tessdata,
        )
        return page.get_text(textpage=layer)


def same_question(left: str, right: str) -> bool:
    return words(left) == words(right) or similarity(left, right, width=2) >= 0.76


def shared_passages(corpus: CorpusData) -> set[Key]:
    """Quarantine both copies of any repeated or near-repeated cross-split passage."""
    items = [(key, corpus.split(key), words(item.text)) for key, item in corpus.evidence.items()]
    shingles = {
        key: set(zip(tokens, tokens[1:], tokens[2:], strict=False)) for key, _, tokens in items
    }
    blocked = set()
    for i, (left, owner, text) in enumerate(items):
        for right, other, candidate in items[i + 1 :]:
            if owner == other:
                continue
            a, b = shingles[left], shingles[right]
            if text == candidate or (a and b and len(a & b) / len(a | b) >= 0.85):
                blocked.update((left, right))
    return blocked


def validate(rows: list[Triplet], corpus: CorpusData) -> dict:
    if not rows:
        raise ValueError("Dataset vide.")
    ids = set()
    pairs = set()
    question_owner = {}
    distinct_questions = {}
    passage_owner = {}
    passages_by_split: dict[str, dict[str, str]] = {}
    doc_owner = {}
    edition_hashes = {}
    page_texts = {}
    shared = shared_passages(corpus)
    for row in rows:
        p, n = row.positive_key, row.negative_key
        if p not in corpus.evidence or n not in corpus.evidence:
            raise ValueError(f"Référence d’élément absente pour {row.triplet_id}.")
        positive, negative = corpus.evidence[p], corpus.evidence[n]
        if (row.positive_text, row.negative_text) != (positive.text, negative.text):
            raise ValueError("Texte différent de l’index.")
        if (
            row.split != corpus.split(p)
            or row.split != corpus.split(n)
            or (row.equipment_group_id, row.equipment_family)
            != (positive.equipment, positive.family)
        ):
            raise ValueError("Fuite entre ensembles ou métadonnées d’équipement incorrectes.")
        if p in shared or n in shared:
            raise ValueError("Passage dupliqué ou quasi dupliqué dans un autre ensemble.")
        pair = (words(row.question), p, n[:3])
        if row.triplet_id in ids or pair in pairs or row.triplet_id != make_id(row.question, p, n):
            raise ValueError("Triplet dupliqué ou identifiant incorrect.")
        ids.add(row.triplet_id)
        pairs.add(pair)
        normalized = words(row.question)
        if question_owner.setdefault(normalized, row.split) != row.split:
            raise ValueError("Question présente dans plusieurs ensembles.")
        distinct_questions[normalized] = row.question
        if not any(contains(positive.text, anchor) for anchor in row.answer_anchors):
            raise ValueError("Aucun indice de réponse dans le passage positif.")
        if possible_answer(positive, negative, row.answer_anchors) or detect_injection(
            negative.text
        ):
            raise ValueError("Faux négatif potentiel ou instruction dans la source.")
        pdf_key = (p[:3], positive.origin)
        if pdf_key not in page_texts:
            page_texts[pdf_key] = source_page(corpus.pdfs[p[:2]], p[2], positive.origin)
        if not any(contains(page_texts[pdf_key], anchor) for anchor in row.answer_anchors):
            raise ValueError(f"Indice absent du PDF source de {row.triplet_id}.")
        for item in (positive, negative):
            # Compare full contents across splits as well as identifiers and PDF hashes.
            text_hash = fingerprint(words(item.text))
            for owners, value in (
                (passage_owner, text_hash),
                (doc_owner, item.key[0]),
                (edition_hashes, corpus.hashes[item.key[:2]]),
            ):
                if owners.setdefault(value, row.split) != row.split:
                    raise ValueError("Document, édition ou passage commun à plusieurs ensembles.")
            passages_by_split.setdefault(row.split, {})[text_hash] = item.text
    questions = list(distinct_questions.values())
    for i, first in enumerate(questions):
        for second in questions[i + 1 :]:
            if same_question(first, second):
                raise ValueError(f"Questions quasi dupliquées : {first!r} et {second!r}.")
    splits = list(passages_by_split.values())
    for index, left in enumerate(splits):
        for right in splits[index + 1 :]:
            if any(similarity(a, b) >= 0.85 for a in left.values() for b in right.values()):
                raise ValueError("Passages quasi dupliqués entre ensembles.")
    return {
        "validated": len(rows),
        "questions": len(questions),
        "by_split": dict(Counter(row.split for row in rows)),
        "by_family": dict(Counter(row.equipment_family for row in rows)),
        "by_category": dict(Counter(row.category for row in rows)),
        "by_negative_type": dict(Counter(row.negative_type for row in rows)),
        "by_status": {
            status: sum(row.annotation_status == status for row in rows)
            for status in ("pending", "accepted", "rejected", "needs_correction")
        },
        "checks": {
            "exact_duplicates": 0,
            "near_duplicate_questions": 0,
            "near_duplicate_passages_across_splits": 0,
            "cross_split_leaks": 0,
        },
    }


def index_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--schema", required=True)
    parser.add_argument("--root", type=Path, required=True)


def lot_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--lot-manifest", type=Path)


def load_review_corpus(args) -> CorpusData:
    extra = {}
    if args.lot_manifest:
        partition = json.loads(args.lot_manifest.read_text(encoding="utf-8"))["partition"]
        original = frozen_partition()
        if any(partition.get(name) != split for name, split in original.items()):
            raise ValueError("Le manifeste du lot a modifié les frontières E3.1.")
        extra = {name: split for name, split in partition.items() if name not in original}
    return load_corpus(
        open_index(args.schema, args.root), manifest_path=args.manifest, extra_equipment=extra,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Vérification du dataset candidat E3.2.")
    index_arguments(parser)
    parser.add_argument("dataset", type=Path)
    lot_arguments(parser)
    args = parser.parse_args()
    corpus = load_review_corpus(args)
    rows = read_jsonl(args.dataset)
    print(json.dumps(validate(rows, corpus), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
