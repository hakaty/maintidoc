"""Evaluate M10 text retrieval on passage judgments checked against the PDFs."""

import argparse
import hashlib
import json
import os
import subprocess
import unicodedata
from collections import Counter
from functools import lru_cache
from importlib.metadata import version
from math import log2
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Literal

import httpx
import pymupdf
import sqlalchemy as sa
import yaml
from huggingface_hub import try_to_load_from_cache
from llama_index.core.vector_stores.utils import metadata_dict_to_node
from pydantic import BaseModel, Field

from app.config import get_settings
from app.corpus.index import CorpusIndex, SearchScope
from app.corpus.manifest import load_manifest, resolve_under, sha256_file
from app.corpus.search import _local_ollama, search_text
from app.indexing.embedder import unload_query_embedder
from app.ingestion.ocr import OCRSettings, bounded_dpi, needs_ocr
from app.rag.retriever import QUERY_REWRITE_PROMPT_PATH

GOLD = Path("eval/corpus_ranking_gold_v1.yaml")
MANIFEST = Path("data/corpus/manifest.json")
TOP_K = 10
SPLITS = ("train_pool", "validation", "test")
PassageKey = tuple[str, str, int, str]


class Annotation(BaseModel):
    origin: Literal["assistant_source_annotation"]
    source_verification: Literal["pdf_and_index_checked"]
    human_review: Literal["pending"]


class Passage(BaseModel):
    document_id: str
    document_version: str
    page: int = Field(ge=1)
    element_id: str
    grade: Literal[1, 2]
    excerpt: str = Field(min_length=1)
    source: Literal["native", "ocr"]

    @property
    def key(self) -> PassageKey:
        return self.document_id, self.document_version, self.page, self.element_id


class Question(BaseModel):
    id: str
    kind: Literal["simple", "multi_source", "near_match", "ambiguous", "ocr"]
    split: Literal["train_pool", "validation", "test"]
    question: str = Field(min_length=1)
    equipment_ids: list[str] = Field(min_length=1)
    equipment_families: list[str] = Field(min_length=1)
    relevance: str = Field(min_length=1)
    annotation: Annotation
    passages: list[Passage] = Field(min_length=1)


class Gold(BaseModel):
    version: Literal[1]
    split_equipment: dict[str, list[str]]
    questions: list[Question] = Field(min_length=1)


def normalize(value: str) -> str:
    return unicodedata.normalize("NFC", " ".join(value.split())).casefold()


def text_sha256(path: Path) -> str:
    """Hash versioned text independently of the checkout's line endings."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def score(ranking: list[PassageKey], judgments: dict[PassageKey, int]) -> dict[str, float]:
    """Duplicates occupy a rank but receive no second gain."""
    seen = set()
    grades = []
    for key in ranking[:TOP_K]:
        grades.append(judgments.get(key, 0) if key not in seen else 0)
        seen.add(key)

    def dcg(values: list[int]) -> float:
        return sum((2**grade - 1) / log2(rank + 1) for rank, grade in enumerate(values[:5], 1))

    ideal = sorted((grade for grade in judgments.values() if grade > 0), reverse=True)
    if not ideal:
        raise ValueError("Toute question mesurée doit avoir au moins un passage pertinent.")
    return {
        "recall_at_5": sum(grade > 0 for grade in grades[:5]) / len(ideal),
        "ndcg_at_5": dcg(grades) / dcg(ideal),
        "mrr_at_10": next((1 / rank for rank, grade in enumerate(grades, 1) if grade > 0), 0.0),
    }


def validate_split(gold: Gold, specs: dict) -> dict:
    if set(gold.split_equipment) != set(SPLITS):
        raise ValueError("Les trois ensembles doivent être déclarés.")
    membership = [
        (equipment, name) for name, members in gold.split_equipment.items() for equipment in members
    ]
    owners = dict(membership)
    if len(owners) != len(membership) or set(owners) != {
        spec["equipment_id"] for spec in specs.values()
    }:
        raise ValueError("Les équipements doivent former une partition du corpus.")
    questions = gold.questions
    if len({q.id for q in questions}) != len(questions) or len({
        normalize(q.question) for q in questions
    }) != len(questions):
        raise ValueError("Question ou identifiant dupliqué.")
    excerpt_splits = {}
    for question in questions:
        if len({ref.key for ref in question.passages}) != len(question.passages):
            raise ValueError(f"Passage dupliqué dans {question.id}.")
        versions = [(ref.document_id, ref.document_version) for ref in question.passages]
        if not all(key in specs for key in versions):
            raise ValueError(f"Édition inconnue dans {question.id}.")
        evidence = [specs[key] for key in versions]
        equipments = {spec["equipment_id"] for spec in evidence}
        families = {spec["equipment_type"] for spec in evidence}
        if (
            equipments != set(question.equipment_ids)
            or families != set(question.equipment_families)
            or {owners[equipment] for equipment in equipments} != {question.split}
        ):
            raise ValueError(f"Référence hors de l’ensemble de {question.id}.")
        for ref in question.passages:
            excerpt = normalize(ref.excerpt)
            if excerpt_splits.setdefault(excerpt, question.split) != question.split:
                raise ValueError(f"Extrait commun à plusieurs ensembles dans {question.id}.")
    doc_splits: dict[str, str] = {}
    hash_splits: dict[str, str] = {}
    for spec in specs.values():
        split = owners[spec["equipment_id"]]
        for keys, key in ((doc_splits, spec["document_id"]), (hash_splits, spec["sha256"])):
            if keys.setdefault(key, split) != split:
                raise ValueError("Un même document ou PDF traverse plusieurs ensembles.")
    editions = Counter(owners[spec["equipment_id"]] for spec in specs.values())
    return {
        name: {
            "equipment": sorted(gold.split_equipment[name]),
            "editions": editions[name],
            "questions": sum(q.split == name for q in questions),
        }
        for name in SPLITS
    }


def catalog_snapshot(index: CorpusIndex) -> tuple[dict, dict, dict]:
    engine = sa.create_engine(index.url, hide_parameters=True)
    try:
        with engine.connect() as conn:
            inspector = sa.inspect(conn)
            if not all(inspector.has_table(name, schema=index.schema) for name in (
                "documents", "data_text", "data_images"
            )):
                raise ValueError("L’index isolé doit être restauré avant l’évaluation.")
            server = conn.execute(sa.text(
                "SELECT current_setting('server_version') AS postgresql, extversion AS pgvector "
                "FROM pg_extension WHERE extname = 'vector'"
            )).mappings().one()
    finally:
        engine.dispose()
    catalog = {
        (row["spec"]["document_id"], row["spec"]["document_version"]): row
        for row in index.records()
    }
    digest = hashlib.sha256()
    nodes = {}
    table = index.text._table_class.__table__
    with index.text.client.connect() as conn:
        rows = conn.execute(
            sa.select(table.c.text, table.c.metadata_, table.c.embedding).order_by(table.c.node_id)
        )
        for row in rows:
            metadata = metadata_dict_to_node(row.metadata_, text=row.text).metadata
            if metadata.get("content_type") != "text":
                continue
            key = tuple(metadata[name] for name in (
                "document_id", "document_version", "page", "element_id"
            ))
            origin = metadata.get("text_origin")
            nodes[key] = row.text, origin
            entry = [key, row.text, origin, [float(value) for value in row.embedding]]
            digest.update(json.dumps(entry, ensure_ascii=False, separators=(",", ":")).encode())
    return catalog, nodes, {**server, "text_snapshot_sha256": digest.hexdigest()}


def verify_sources(gold: Gold, catalog: dict, nodes: dict, root: Path, ocr: OCRSettings) -> dict:
    pdfs = {}
    for edition, record in catalog.items():
        source = resolve_under(root, f'{record["release"]}/source.pdf')
        if sha256_file(source) != record["spec"]["sha256"]:
            raise ValueError(f"Empreinte PDF différente pour {edition}.")
        pdfs[edition] = source

    @lru_cache
    def page_text(edition: tuple[str, str], page_number: int, source: str) -> str:
        with pymupdf.open(pdfs[edition]) as pdf:
            if page_number > len(pdf):
                raise ValueError(f"Page inconnue pour {edition}.")
            page = pdf[page_number - 1]
            if source == "native":
                return normalize(page.get_text())
            if not needs_ocr(page):
                raise ValueError(f"Le passage de {edition} n’est pas sur une page scannée.")
            layer = page.get_textpage_ocr(
                language=ocr.language, dpi=bounded_dpi(page, ocr), full=True, tessdata=ocr.tessdata
            )
            return normalize(page.get_text(textpage=layer))

    distinct = {}
    text_splits = {}
    owners = {equipment: name for name, ids in gold.split_equipment.items() for equipment in ids}
    for key, (text, _) in nodes.items():
        equipment = catalog[key[:2]]["spec"]["equipment_id"]
        split = owners[equipment]
        if text_splits.setdefault(normalize(text), split) != split:
            raise ValueError("Un passage indexé identique traverse plusieurs ensembles.")
    for question in gold.questions:
        for passage in question.passages:
            if passage.key not in nodes:
                raise ValueError(f"Référence absente de l’index dans {question.id}.")
            text, origin = nodes[passage.key]
            quote = normalize(passage.excerpt)
            if (
                not quote or passage.source != origin or quote not in normalize(text)
                or quote not in page_text(passage.key[:2], passage.page, passage.source)
            ):
                raise ValueError(f"Extrait ou provenance non confirmé dans {question.id}.")
            distinct[passage.key] = passage.source
    return {
        "pdf_hashes_checked": len(pdfs),
        "positive_judgments_checked": sum(len(question.passages) for question in gold.questions),
        "distinct_passages_checked": len(distinct),
        "distinct_ocr_passages_checked": sum(origin == "ocr" for origin in distinct.values()),
        "human_reviews": 0,
    }


def aggregate(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Un ensemble de l’évaluation est vide.")
    relevant_counts = Counter(row["relevant_passages"] for row in rows)
    return {
        "questions": len(rows),
        "relevant_per_question": dict(sorted(relevant_counts.items())),
        **{metric: mean(row["metrics"][metric] for row in rows) for metric in rows[0]["metrics"]},
        "median_retrieval_ms": median(row["retrieval_ms"] for row in rows),
    }


def evaluate(index: CorpusIndex, gold: Gold) -> dict:
    rows = []
    for question in gold.questions:
        start = perf_counter()
        nodes = search_text(index, question.question, SearchScope(), k=TOP_K, content_type="text")
        elapsed = (perf_counter() - start) * 1000
        keys = [(n.document_id, n.document_version, n.page, n.element_id) for n in nodes]
        judgments = {passage.key: passage.grade for passage in question.passages}
        rows.append({
            "id": question.id, "split": question.split, "relevant_passages": len(judgments),
            "retrieval_ms": round(elapsed, 3), "ranking": keys, "metrics": score(keys, judgments),
        })
    return {
        "overall": aggregate(rows),
        "by_split": {
            name: aggregate([row for row in rows if row["split"] == name]) for name in SPLITS
        },
        "rows": rows,
    }


def local_expansion_model(index: CorpusIndex) -> dict:
    if not _local_ollama(index):
        raise ValueError("Les reformulations d’évaluation nécessitent Ollama local.")
    settings = index.settings
    response = httpx.get(settings.ollama_base_url.rstrip("/") + "/api/tags", timeout=10)
    response.raise_for_status()
    for row in response.json()["models"]:
        if row["name"] == settings.ollama_llm_model:
            return {
                "name": row["name"], "digest": row["digest"],
                "prompt_sha256": text_sha256(QUERY_REWRITE_PROMPT_PATH),
            }
    raise ValueError("Le modèle de reformulation doit déjà être installé localement.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation de référence E3.1 sans reranker.")
    parser.add_argument("--schema", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=GOLD)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--tessdata", default=os.getenv("CORPUS_TESSDATA"))
    parser.add_argument("--include-expansion", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = get_settings().model_copy(update={"device": "cpu", "embed_query_device": "cpu"})
    index = CorpusIndex(base, args.schema, args.root)
    expansion_model = local_expansion_model(index) if args.include_expansion else None
    catalog, nodes, snapshot_details = catalog_snapshot(index)
    specs = {edition: record["spec"] for edition, record in catalog.items()}
    published = {
        spec.key: spec.model_dump(mode="json") for spec in load_manifest(args.manifest).documents
    }
    if specs != published or not all(spec["synthetic"] for spec in specs.values()):
        parser.error("L’index doit correspondre au manifeste synthétique fourni.")
    gold = Gold.model_validate(yaml.safe_load(args.gold.read_text(encoding="utf-8")))
    splits = validate_split(gold, specs)
    checks = verify_sources(gold, catalog, nodes, index.root, OCRSettings(tessdata=args.tessdata))
    snapshot = try_to_load_from_cache(
        base.embedding_model, "config.json", cache_dir=base.models_dir
    )
    revision = Path(snapshot).parent.name if isinstance(snapshot, str) else None
    settings = base.model_dump(include={
        "embedding_model", "embedding_max_length", "embed_query_device", "pgvector_hybrid_search",
        "pgvector_text_search_config", "rag_min_score", "rag_context_budget_tokens", "rag_rrf_k",
        "rag_expansion_skip_score",
    })
    summary = {
        "version": 1, "gold_sha256": text_sha256(args.gold),
        "manifest_sha256": text_sha256(args.manifest),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "evaluator_sha256": text_sha256(Path(__file__)),
        "versions": {package: version(package) for package in (
            "sentence-transformers", "transformers", "torch", "llama-index-vector-stores-postgres",
            "PyMuPDF",
        )},
        "index": {
            "schema": index.schema, "profile": index.profile, "editions": len(catalog),
            "text_passages": len(nodes), **snapshot_details,
        },
        "parameters": {
            **settings, "embedding_revision": revision,
            "k": TOP_K, "mode": "hybrid", "scope": "all_corpus", "content_type": "text",
            "reranker": None, "expansion_model": expansion_model,
        },
        "source_checks": checks, "splits": splits, "runs": {},
    }
    try:
        for expansion in (False, True) if args.include_expansion else (False,):
            index.settings = base.model_copy(update={"rag_query_expansion": expansion})
            label = "with_expansion" if expansion else "without_expansion"
            run = evaluate(index, gold)
            summary["runs"][label] = run
            print(label, json.dumps(run["overall"], ensure_ascii=False), flush=True)
    finally:
        unload_query_embedder()
    rendered = json.dumps(summary, ensure_ascii=False, indent=2)
    args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
