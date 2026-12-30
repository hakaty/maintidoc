"""Recover a traceable reranker dataset without repeating Ollama calls."""

import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import yaml

from app.corpus.manifest import sha256_file
from eval.reranker.auto_dataset import read_inputs
from eval.reranker.auto_exports import dump, human_gate, read_human_snapshot, write_records
from eval.reranker.auto_judge import SourceAudit
from eval.reranker.auto_resolution import readiness
from eval.reranker.balance_dataset import CATALOG as EXTENSION
from eval.reranker.balance_dataset import read_extension
from eval.reranker.build_dataset import QUESTIONS, read_seeds
from eval.reranker.dataset_schema import Triplet, contains, read_jsonl, words
from eval.reranker.recovery_facts import CATALOG, FACTS, build_facts, fact_inputs, pairs
from eval.reranker.validate_dataset import (
    GOLD,
    index_arguments,
    load_review_corpus,
    lot_arguments,
    same_question,
    validate,
)

PREVIOUS_SHA = "85d8ffaa0005a2a78ea65d2a517327aa9daeff584c1952e5c753b8490cf9fe2d"
UNCERTAIN_SHA = "1c5ad25633af9b0c38b5f5517288e5040ec0c7258261f3f7de15938d1a1c5512"
SPLITS = ("train", "validation", "test")


def checked_records(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(
            f"Le fichier source publié ne correspond pas à l’empreinte attendue : {path.name}."
        )
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def quote_state(row: Triplet, vote: dict | None, audit: SourceAudit) -> str:
    quote = (vote or {}).get("quote", "")
    if not words(quote):
        return "empty"
    if not contains(row.positive_text, quote):
        return "not_in_extracted_passage"
    if not contains(audit.page(audit.corpus.evidence[row.positive_key]), quote):
        return "not_in_pdf"
    if not any(contains(quote, anchor) for anchor in row.answer_anchors):
        return "missing_answer_anchor"
    return "verified"


def diagnose(uncertain, audit):
    causes, deltas, quotes, negatives, types, same_context, origins = (
        Counter(),
        Counter(),
        Counter(),
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    for entry in uncertain:
        row = Triplet.model_validate(entry["triplet"])
        auto = entry["automatic"]
        causes[auto["reason"]] += 1
        origins["repair" if auto.get("replaces") else "original"] += 1
        types[row.negative_type] += 1
        p = audit.corpus.evidence[row.positive_key]
        n = audit.corpus.evidence[row.negative_key]
        if p.equipment == n.equipment and p.key[1] == n.key[1]:
            same_context["same_model_version"] += 1
        for stage in ("primary", "challenge"):
            vote = auto.get(stage)
            if vote:
                negatives[f"{stage}:{vote['negative']}"] += 1
                if vote["positive"] == "P":
                    quotes[f"{stage}:{quote_state(row, vote, audit)}"] += 1
        primary, second = auto.get("primary"), auto.get("challenge")
        if primary and second:
            mask = (
                primary["positive"] != second["positive"],
                primary["negative"] != second["negative"],
            )
            deltas[
                {
                    (True, True): "both",
                    (True, False): "positive_only",
                    (False, True): "negative_only",
                    (False, False): "neither",
                }[mask]
            ] += 1
            if primary["negative"] != second["negative"] and (
                primary["negative"] == "E" or second["negative"] == "E"
            ):
                deltas["negative_disagreements_involving_easy"] += 1
    return {
        "cases": len(uncertain),
        "origins": origins,
        "decisions": causes,
        "vote_differences": deltas,
        "negative_votes": negatives,
        "negative_types": types,
        "same_model_and_version": same_context["same_model_version"],
        "proof_checks_for_positive_votes": quotes,
        "new_ollama_calls": 0,
    }


def make_fact_record(row, positive, negative):
    return {
        "triplet": row.model_dump(mode="json"),
        "automatic": {
            "status": "AUTO_ACCEPTED",
            "method": "source_fact_contrast_v1",
            "reason": "Réponses de même type et de périmètres différents attestées par les PDF.",
            "positive": positive,
            "negative": negative,
        },
        "human": {"status": "pending", "provenance": None},
    }


def seed_registry() -> dict:
    seeds = {
        seed.question: (seed.document, seed.version, seed.page, seed.anchors, "")
        for seed in read_seeds(QUESTIONS)
    }
    for document in read_extension(EXTENSION):
        for _, anchor, question, quote in document["facts"]:
            seeds[question] = (document["id"], "v1", 1, [anchor], quote)
    return seeds


def confirmed_quote(row, audit, seeds):
    seed = seeds.get(row.question)
    if (
        not seed
        or row.positive_key[:3] != seed[:3]
        or set(row.answer_anchors) != set(seed[3])
        or re.search(r"\bet\s+(?:quel|quelle|combien|comment|où)\b", row.question, re.I)
        or audit.check(row)
    ):
        return None
    if seed[4]:
        return seed[4] if audit.quote_supported(row, seed[4]) else None
    if not any(len(words(anchor)) >= 2 or len(anchor) >= 5 for anchor in seed[3]):
        return None
    chunks = re.split(r"(?<=[.!?])\s+|\n", row.positive_text)
    matches = [chunk.strip() for chunk in chunks if audit.quote_supported(row, chunk)]
    return matches[0] if len(matches) == 1 else None


def restore_agreements(uncertain, preserved, audit, seeds, journal):
    prior = {row.triplet_id for row in preserved}
    questions = {row.question for row in preserved}
    pairs = {(row.question, row.positive_key, row.negative_key[:3]) for row in preserved}
    restored = []
    for entry in uncertain:
        row = Triplet.model_validate(entry["triplet"])
        auto = entry["automatic"]
        pair = (row.question, row.positive_key, row.negative_key[:3])
        if (
            row.split == "test"
            or row.triplet_id in prior
            or pair in pairs
            or auto["deterministic"] != "verified"
            or row.triplet_id in journal
            or any(
                (vote or {}).get("positive") != "P" or (vote or {}).get("negative") != "H"
                for vote in (auto.get("primary"), auto.get("challenge"))
            )
            or any(q != row.question and same_question(q, row.question) for q in questions)
        ):
            continue
        if quote := confirmed_quote(row, audit, seeds):
            restored.append(
                (
                    row,
                    entry
                    | {
                        "automatic": auto
                        | {
                            "status": "AUTO_ACCEPTED",
                            "method": "cached_consensus_exact_pdf_quote",
                            "reason": "Accord des modèles. Preuve relue dans le PDF d’origine.",
                            "previous_status": auto["status"],
                            "verified_quote": quote,
                            "verified_pdf_sha256": audit.corpus.hashes[row.positive_key[:2]],
                        },
                    },
                )
            )
            prior.add(row.triplet_id)
            pairs.add(pair)
            questions.add(row.question)
    return restored


def build_result(args):
    originals, digests = read_inputs(args)
    auto_path = args.previous / "dataset_auto_validated.jsonl"
    previous = checked_records(auto_path, PREVIOUS_SHA)
    uncertain = checked_records(args.previous / "uncertain.jsonl", UNCERTAIN_SHA)
    journal = read_human_snapshot(args.state_backup, digests)
    corpus = load_review_corpus(args)
    audit = SourceAudit(corpus)
    history = {row.triplet_id: row for row in read_jsonl(args.historical) if row.split == "test"}
    protected = yaml.safe_load(GOLD.read_text(encoding="utf-8"))["questions"]

    preserved = [Triplet.model_validate(entry["triplet"]) for entry in previous]
    human_accepted = [
        row for row in originals if journal.get(row.triplet_id, {}).get("decision") == "accepted"
    ]
    known = {row.triplet_id for row in preserved}
    human_only = [row for row in human_accepted if row.triplet_id not in known]
    human_records = [
        {
            "triplet": row.model_dump(mode="json"),
            "automatic": {"status": "not_adjudicated_by_recovery"},
            "human": {"status": "accepted", "provenance": "sqlite_snapshot"},
        }
        for row in human_accepted
    ]
    if any(
        row.split == "test" and history.get(row.triplet_id) != row for row in preserved + human_only
    ):
        raise ValueError("Le test historique a été modifié.")
    if any(
        journal.get(row.triplet_id, {}).get("decision") in {"rejected", "needs_correction"}
        for row in preserved
    ):
        raise ValueError(
            "Une décision humaine récente contredit le lot conservé. La résoudre avant export."
        )

    entries, roles = fact_inputs()
    if args.development:
        entries = [
            item
            for item in entries
            if any(key[:2] == item[0] and corpus.split(key) != "test" for key in corpus.evidence)
        ]
    facts, unresolved = build_facts(audit, entries, roles)
    restored = restore_agreements(
        uncertain, preserved + human_only, audit, seed_registry(), journal
    )
    rescued_rows = [row for row, _ in restored]
    # E3.1 and the historical test are never replaced; protect question collisions as well.
    new = pairs(
        facts,
        preserved + human_only + rescued_rows,
        [item["question"] for item in protected],
        audit,
        blocked_ids=set(journal),
    )
    recovered = [make_fact_record(row, positive, negative) for row, positive, negative in new]
    additions = [entry for entry in human_records if entry["triplet"]["triplet_id"] not in known]
    all_records = previous + additions + [entry for _, entry in restored] + recovered
    all_rows = preserved + human_only + rescued_rows + [row for row, _, _ in new]
    quality = validate(all_rows, corpus)
    status = readiness(originals, all_rows, quality)
    status.pop("hard_negatives_semantic")
    status["negative_verification"] = {
        "previous_semantic": len(previous),
        "human_only": len(additions),
        "cached_consensus": len(restored),
        "source_contrast": len(recovered),
    }
    status["human_gate"] = human_gate(originals + [row for row, _, _ in new], journal)
    status["final_protocol_ready"] = (
        status["technical_experimental_ready"] and status["human_gate"]["passed"]
    )
    stable_test = [item for item in all_records if item["triplet"]["split"] == "test"]
    new_questions = {row.question for row, _, _ in new}
    evidence_report = {
        "facts": len(facts),
        "facts_without_exact_evidence": len(unresolved),
        "facts_by_split": Counter(corpus.split(fact.source.key) for fact in facts),
        "source_fact_triplets": len(recovered),
        "source_fact_questions": len(new_questions),
        "new_question_count": len(new_questions - {row.question for row in originals}),
        "new_triplets_by_split": Counter(row.split for row, _, _ in new),
        "new_triplets_by_property": Counter(proof["slot"] for _, proof, _ in new),
        "historical_test_archive": len(history),
        "historical_auto_preserved": len(preserved),
        "accepted_by_human_distinct": len(human_records),
        "human_only_added": len(additions),
        "prior_consensus_recovered": len(restored),
        "ollama_calls": 0,
        "prior_uncertain_diagnosis": diagnose(uncertain, audit) if not args.development else None,
        "readiness": status,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(auto_path, args.output / "prior_auto_preserved.jsonl")
    write_records(args.output / "human_reviewed.jsonl", human_records)
    write_records(args.output / "new_source_verified.jsonl", recovered)
    write_records(args.output / "quote_recovered.jsonl", [entry for _, entry in restored])
    write_records(args.output / "dataset_verified.jsonl", all_records)
    for split in SPLITS:
        records = (
            stable_test
            if split == "test"
            else [item for item in all_records if item["triplet"]["split"] == split]
        )
        write_records(args.output / f"{split}.jsonl", records)
    dump(args.output / "report.json", evidence_report)
    dump(
        args.output / "manifest.json",
        {
            "protocol": "e32-recovery-v1",
            "files": {p.name: sha256_file(p) for p in sorted(args.output.iterdir())},
            "historical_sha256": sha256_file(args.historical),
            "candidates_sha256": sha256_file(args.dataset),
            "fact_catalog_sha256": sha256_file(FACTS),
            "corpus_content_sha256": sha256_file(CATALOG),
            "extension_sha256": sha256_file(EXTENSION),
            "previous_uncertain_sha256": UNCERTAIN_SHA,
            "e31_sha256": sha256_file(GOLD),
            "index_sha256": corpus.index_sha256,
            "previous_auto_sha256": PREVIOUS_SHA,
            "human_snapshot_sha256": sha256_file(args.state_backup),
            "development": args.development,
        },
    )
    print(f"Faits vérifiés · {len(facts)} · {len(unresolved)} exclus faute de preuve exacte")
    print(f"Triplets nouveaux · {len(new)} · {dict(evidence_report['new_triplets_by_split'])}")
    print(f"Lot exporté · {len(all_rows)} · {status['by_split']}")
    print(f"Préparation expérimentale · {status['technical_experimental_ready']}")
    return evidence_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit et reconstruction déterministe E3.2.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--state-backup", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development", action="store_true")
    index_arguments(parser)
    lot_arguments(parser)
    build_result(parser.parse_args())


if __name__ == "__main__":
    main()
