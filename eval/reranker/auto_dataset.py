"""Run E3.2-AUTO and write a source-anchored dataset separate from human review."""

import argparse
import os
from collections import Counter
from pathlib import Path

from app.config import get_settings
from app.corpus.manifest import sha256_file
from app.indexing.embedder import unload_query_embedder
from eval.reranker.auto_exports import dump, export, human_gate, read_human_snapshot
from eval.reranker.auto_judge import PROMPTS, LocalJudge, SourceAudit
from eval.reranker.auto_resolution import (
    ACCEPTED,
    alternatives,
    assess,
    readiness,
    record,
    semantic_pass,
)
from eval.reranker.balance_dataset import INITIAL_SHA
from eval.reranker.dataset_schema import Triplet, read_jsonl
from eval.reranker.mine_hard_negatives import hybrid_candidates
from eval.reranker.prevalidate import ACCEPT, read_recommendations
from eval.reranker.review_store import dataset_identity, review_groups
from eval.reranker.validate_dataset import (
    frozen_partition,
    index_arguments,
    load_review_corpus,
    lot_arguments,
    open_index,
    shared_passages,
    validate,
)

CANDIDATES_SHA = "d703fb03ccc13c30e7d991dcf65c1d6ed74acb228d8909d1593b0f154122e054"
SPLITS = ("train", "validation", "test")


def read_inputs(args):
    if sha256_file(args.dataset) != CANDIDATES_SHA or sha256_file(args.historical) != INITIAL_SHA:
        raise ValueError("Les jeux E3.2 publiés doivent rester identiques.")
    frozen_partition()
    rows = read_jsonl(args.dataset)
    historical = {row.triplet_id: row for row in read_jsonl(args.historical) if row.split == "test"}
    if any(historical.get(row.triplet_id) != row for row in rows if row.split == "test"):
        raise ValueError("Un triplet test a changé par rapport à la banque historique.")
    _, digests = dataset_identity(rows)
    return rows, digests


def batches(rows: list[Triplet], stage: str, audit: SourceAudit):
    groups = list(review_groups(rows).values())
    if stage == "challenge":
        groups = [
            group[offset : offset + 5] for group in groups for offset in range(0, len(group), 5)
        ]
    current = []
    chars = 0
    for group in groups:
        cost = (
            len(group[0].question)
            + len(group[0].positive_text)
            + sum(len(row.negative_text) + 100 for row in group)
        )
        if stage == "challenge":
            keys = [group[0].positive_key, *(row.negative_key for row in group)]
            cost += sum(min(4200, len(audit.page(audit.corpus.evidence[key]))) for key in keys)
        if current and (
            len(current) == 4 or cost + chars > 11500 or group[0].split != current[0][0].split
        ):
            yield current
            current, chars = [], 0
        current.append(group)
        chars += cost
    if current:
        yield current


def run_judgments(rows, audit, judge, stage):
    results = {}
    done = 0
    for batch in batches(rows, stage, audit):
        results.update(judge.judge(batch, audit, stage))
        done += sum(map(len, batch))
        if len(rows) == done or done // 50 != (done - sum(map(len, batch))) // 50:
            print(
                f"Ollama {stage} · {done}/{len(rows)} · {len(results)} sorties valides", flush=True
            )
    return results


def run_resolution(
    args, rows, ordered, digests, advice, audit, judge, counter_judge, deterministic, primary
):
    human = read_human_snapshot(args.state_backup, digests)
    doubtful = [
        row
        for row in ordered
        if advice[row.triplet_id].recommendation != ACCEPT
        or deterministic[row.triplet_id]
        or row.positive_key in audit.table_text_fallbacks
        or row.negative_key in audit.table_text_fallbacks
        or not semantic_pass(row, primary.get(row.triplet_id), audit)
    ]
    second = run_judgments(doubtful, audit, counter_judge, "challenge")
    second_ids = {row.triplet_id for row in doubtful}
    results = {
        row.triplet_id: assess(
            row,
            deterministic[row.triplet_id],
            primary.get(row.triplet_id),
            second.get(row.triplet_id),
            audit,
            second_required=row.triplet_id in second_ids,
        )
        for row in rows
    }
    originals = [
        record(
            row,
            results[row.triplet_id],
            audit,
            primary.get(row.triplet_id),
            second.get(row.triplet_id),
            human,
        )
        for row in rows
    ]
    print(
        f"Verdicts initiaux · {dict(Counter(item.status for item in results.values()))}", flush=True
    )
    corpus = audit.corpus
    index = open_index(args.schema, args.root)

    def fetch(row):
        equipment = sorted(key for key, split in corpus.partition.items() if split == row.split)
        return [key for key, _ in hybrid_candidates(index, row.question, equipment)]

    try:
        proposed, origins = alternatives(
            rows, results, primary, human, audit, shared_passages(corpus), fetch
        )
    finally:
        unload_query_embedder()
    print(f"Corrections candidates · {len(proposed)} · test historique intact", flush=True)
    repairs_primary = run_judgments(proposed, audit, judge, "primary")
    repairs_second = run_judgments(proposed, audit, counter_judge, "challenge")
    repairs = []
    for row in proposed:
        first, second_vote = repairs_primary.get(row.triplet_id), repairs_second.get(row.triplet_id)
        repairs.append(
            record(
                row,
                assess(row, audit.check(row), first, second_vote, audit, second_required=True),
                audit,
                first,
                second_vote,
                human,
                replaces=origins[row.triplet_id],
            )
        )
    accepted = [
        item
        for item in originals + repairs
        if item["automatic"]["status"] == ACCEPTED
        and item["human"]["status"] not in {"rejected", "needs_correction"}
    ]
    accepted_rows = [Triplet.model_validate(item["triplet"]) for item in accepted]
    verified = validate(accepted_rows, corpus) if accepted_rows else {}
    ready = readiness(rows, accepted_rows, verified)
    ready["human_gate"] = human_gate(rows, human)
    metadata = {
        "initial_count": len(rows),
        "primary_valid": len(primary),
        "second_selected": len(doubtful),
        "second_valid": len(second),
        "initial_source_issues": dict(
            Counter(issue or "verified" for issue in deterministic.values())
        ),
        "table_elements_verified_with_text_fallback": len(audit.table_text_fallbacks),
        "previous_priority_resolved": dict(
            Counter(
                results[row.triplet_id].status
                for row in rows
                if advice[row.triplet_id].recommendation != ACCEPT
            )
        ),
        "new_candidates": len(proposed),
        "corrections_retained": sum(bool(item["automatic"]["replaces"]) for item in accepted),
        "human_snapshot": dict(Counter(item["decision"] for item in human.values())),
        "accepted_with_human_validation": sum(
            item["human"]["status"] == "accepted" for item in accepted
        ),
        "index_sha256": corpus.index_sha256,
        "model": {
            "primary": {"name": judge.model, "digest": judge.digest},
            "challenge": {"name": counter_judge.model, "digest": counter_judge.digest},
        },
        "readiness": ready,
    }
    inputs = {
        "candidates": args.dataset,
        "historical": args.historical,
        "prompts": PROMPTS,
        "recommendations": args.recommendations,
        "corpus_manifest": args.manifest,
        "human_snapshot": args.state_backup,
    }
    report = export(args.output, originals, repairs, accepted, metadata, inputs)
    for label in ("previous_priority_resolved", "original_verdicts", "readiness"):
        print(f"{label} · {report[label]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Validation automatique E3.2 sur sources isolées.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--recommendations", type=Path, required=True)
    parser.add_argument("--state-backup", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--model", default=os.getenv("E32_AUTO_MODEL", "qwen2.5:3b"))
    parser.add_argument(
        "--challenge-model",
        default=os.getenv("E32_AUTO_CHALLENGE_MODEL", "qwen2.5:7b-instruct-q3_K_M"),
    )
    index_arguments(parser)
    lot_arguments(parser)
    args = parser.parse_args()
    rows, digests = read_inputs(args)
    corpus = load_review_corpus(args)
    provenance = validate(rows, corpus)
    print(f"Index et sources · {provenance['validated']} références validées", flush=True)
    audit = SourceAudit(corpus)
    deterministic = {row.triplet_id: audit.check(row) for row in rows}
    print(f"Contrôles PDF · {dict(Counter(deterministic.values()))}", flush=True)
    advice = read_recommendations(args.recommendations, digests)
    ordered = [
        row
        for split in SPLITS
        for row in sorted(
            (item for item in rows if item.split == split),
            key=lambda item: advice[item.triplet_id].recommendation == ACCEPT,
        )
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    judge = LocalJudge(get_settings().ollama_base_url, args.model, args.output / "checkpoints")
    primary = run_judgments(ordered, audit, judge, "primary")
    dump(args.output / "primary.json", {key: value.model_dump() for key, value in primary.items()})
    print(
        f"Analyse primaire · {judge.calls} appels · {judge.failures} erreurs de validation",
        flush=True,
    )
    if not args.primary_only:
        counter_judge = LocalJudge(get_settings().ollama_base_url, args.challenge_model, judge.work)
        run_resolution(
            args,
            rows,
            ordered,
            digests,
            advice,
            audit,
            judge,
            counter_judge,
            deterministic,
            primary,
        )


if __name__ == "__main__":
    main()
