"""Build source-anchored triplet candidates using the existing M10 index."""

import argparse
import json
import subprocess
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from huggingface_hub import try_to_load_from_cache

from app.corpus.manifest import sha256_file
from app.indexing.embedder import unload_query_embedder
from eval.reranker.dataset_schema import Triplet, contains, fingerprint, triplet_id, write_jsonl
from eval.reranker.mine_hard_negatives import (
    FETCH_K,
    NEGATIVES_PER_QUESTION,
    hybrid_candidates,
    select,
)
from eval.reranker.validate_dataset import (
    REFERENCE,
    CorpusData,
    index_arguments,
    load_corpus,
    open_index,
    same_question,
    shared_passages,
    source_page,
    validate,
)
from eval.run_corpus_ranking import GOLD, MANIFEST, text_sha256

QUESTIONS = Path(__file__).with_name("questions_v1.txt")
SEED = 20261226


@dataclass(frozen=True)
class Seed:
    document: str
    version: str
    page: int
    category: str
    kind: str
    anchors: list[str]
    question: str


def read_seeds(path: Path) -> list[Seed]:
    seeds = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        if line.startswith("@ "):
            document, edition, page = line[2:].split()
        else:
            category, kind, anchors, question = line.split("|")
            seeds.append(
                Seed(document, edition, int(page), category, kind, anchors.split(";"), question)
            )
    return seeds


def bind_seeds(seeds: list[Seed], corpus: CorpusData):
    bound = []
    errors = []
    pdf_cache = {}
    for seed in seeds:
        page = seed.document, seed.version, seed.page
        choices = [
            item
            for item in corpus.evidence.values()
            if item.key[:3] == page
            and item.kind == seed.kind
            and any(contains(item.text, a) for a in seed.anchors)
        ]
        if len(choices) != 1:
            errors.append(f"{page} ({seed.kind}): {seed.anchors} → {len(choices)} passages")
            continue
        positive = choices[0]
        cache_key = (page, positive.origin)
        if cache_key not in pdf_cache:
            pdf_cache[cache_key] = source_page(corpus.pdfs[page[:2]], page[2], positive.origin)
        if not any(contains(pdf_cache[cache_key], a) for a in seed.anchors):
            errors.append(f"{page}: aucun indice dans la page source pour {seed.question!r}")
        bound.append((seed, positive))
    if errors:
        raise ValueError("\n".join(errors))
    for i, (first, _) in enumerate(bound):
        for second, _ in bound[i + 1 :]:
            if same_question(first.question, second.question):
                raise ValueError(
                    f"Questions quasi dupliquées : {first.question} / {second.question}"
                )
    return bound


def negative_label(positive, negative) -> tuple[str, str]:
    if positive.key[0] == negative.key[0]:
        return "other_revision", "Même document, autre édition."
    if positive.family != negative.family:
        return "other_family", "Résultat hybride proche, autre famille."
    if positive.equipment != negative.equipment:
        return "other_model", "Même famille, autre modèle."
    if negative.kind == "table_row":
        return "related_table", "Ligne d’un tableau apparenté du même équipement."
    if negative.kind == "image_description" or negative.origin == "ocr":
        return "related_ocr_or_figure", "Légende ou passage OCR voisin du même équipement."
    return "adjacent_evidence", "Autre document portant sur le même équipement."


def make_triplets(index, corpus: CorpusData, seeds: list[Seed], seed: int) -> tuple[list, dict]:
    rows = []
    excluded = Counter()
    flagged = []
    bound = bind_seeds(seeds, corpus)
    blocked = frozenset(shared_passages(corpus))
    conflicted = [entry.question for entry, positive in bound if positive.key in blocked]
    if conflicted:
        raise ValueError(f"Positifs présents dans plusieurs ensembles : {conflicted!r}")
    index.initialize()
    for i, (entry, positive) in enumerate(bound, 1):
        split = corpus.split(positive.key)
        groups = sorted(eq for eq, owner in corpus.partition.items() if owner == split)
        candidates = hybrid_candidates(index, entry.question, groups)
        possible = set()
        negatives = select(
            candidates,
            corpus.evidence,
            positive,
            entry.anchors,
            groups,
            seed ^ int(fingerprint(entry.question)[:16], 16),
            excluded,
            possible,
            blocked,
        )
        if possible:
            flagged.append(
                {
                    "question": entry.question,
                    "positive": positive.key,
                    "split": split,
                    "possible_false_negatives": sorted(possible),
                }
            )
        for negative, rank in negatives:
            label, reason = negative_label(positive, negative)
            p, n = positive.key, negative.key
            rows.append(
                Triplet(
                    triplet_id=triplet_id(entry.question, p, n),
                    question=entry.question,
                    positive_text=positive.text,
                    positive_document_id=p[0],
                    positive_document_version=p[1],
                    positive_page=p[2],
                    positive_element_id=p[3],
                    negative_text=negative.text,
                    negative_document_id=n[0],
                    negative_document_version=n[1],
                    negative_page=n[2],
                    negative_element_id=n[3],
                    equipment_family=positive.family,
                    equipment_group_id=positive.equipment,
                    category=entry.category,
                    negative_type=label,
                    split=split,
                    answer_anchors=entry.anchors,
                    negative_rank=rank,
                    negative_reason=reason,
                )
            )
        if i % 20 == 0 or i == len(bound):
            print(
                f"Recherche hybride · {i}/{len(bound)} questions · {len(rows)} candidats",
                flush=True,
            )
    return rows, {
        "exclusions": dict(excluded), "review_queue": flagged,
        "quarantined_passages": len(blocked),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Construction des triplets candidats E3.2.")
    index_arguments(parser)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Le dossier de destination doit être nouveau.")
    index = open_index(args.schema, args.root)
    corpus = load_corpus(index)
    seeds = read_seeds(args.questions)
    try:
        rows, mining = make_triplets(index, corpus, seeds, args.seed)
    finally:
        unload_query_embedder()
    stats = validate(rows, corpus)
    args.output.mkdir(parents=True)
    dataset = args.output / "candidates.jsonl"
    write_jsonl(dataset, rows)
    queue = args.output / "possible_false_negatives.json"
    queue.write_text(
        json.dumps(mining["review_queue"], ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    snapshot = try_to_load_from_cache(
        index.settings.embedding_model,
        "config.json",
        cache_dir=index.settings.models_dir,
    )
    manifest = {
        "version": 1,
        "seed": args.seed,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "implementation_sha256": {
            path.name: text_sha256(path) for path in sorted(Path(__file__).parent.glob("*.py"))
        },
        "fingerprints": {
            "questions": text_sha256(args.questions),
            "corpus_manifest": text_sha256(MANIFEST),
            "e31_gold": text_sha256(GOLD),
            "e31_baseline": text_sha256(REFERENCE),
            "index": corpus.index_sha256,
            "candidates": sha256_file(dataset),
            "false_negative_queue": sha256_file(queue),
        },
        "models": {
            "embedding": index.settings.embedding_model,
            "device": "cpu",
            "revision": Path(snapshot).parent.name if isinstance(snapshot, str) else None,
            "index_profile": index.profile,
        },
        "packages": {
            name: version(name)
            for name in ("torch", "transformers", "PyMuPDF", "llama-index-vector-stores-postgres")
        },
        "retrieval": {"mode": "hybrid", "fetch_k": FETCH_K, "per_question": NEGATIVES_PER_QUESTION},
        "split_equipment": corpus.partition,
        "questions_authored": len(seeds),
        "corpus_editions": len(corpus.pdfs),
        "corpus_candidate_nodes": len(corpus.evidence),
        "mining": {
            "exclusions": mining["exclusions"],
            "quarantined_passages": mining["quarantined_passages"],
            "questions_with_possible_false_negatives": len(mining["review_queue"]),
        },
        "statistics": stats,
        "candidate_target_met": 800 <= len(rows) <= 1500,
        "human_validation_complete": False,
    }
    rendered = json.dumps(manifest, ensure_ascii=False, indent=2)
    (args.output / "manifest.json").write_text(rendered + "\n", encoding="utf-8", newline="\n")
    print(rendered)


if __name__ == "__main__":
    main()
