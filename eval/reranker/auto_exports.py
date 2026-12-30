"""Audit exports and readiness for the isolated automatic review."""

import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from app.corpus.manifest import sha256_file
from eval.reranker.auto_resolution import ACCEPTED, CORRECT, REJECTED, UNCERTAIN
from eval.reranker.review_dataset import require_training_ready
from eval.reranker.validate_dataset import GOLD


def dump(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)


def write_records(path: Path, records: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def read_human_snapshot(path: Path, digests: dict[str, str]) -> dict:
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        values = db.execute("""
            SELECT triplet_id, digest, decision FROM decisions WHERE sequence IN (
                SELECT max(sequence) FROM decisions GROUP BY triplet_id, digest
            )
        """)
        return {
            row["triplet_id"]: {"decision": row["decision"]}
            for row in values
            if digests.get(row["triplet_id"]) == row["digest"]
        }


def human_gate(rows, human) -> dict:
    reviewed = []
    for row in rows:
        status = human.get(row.triplet_id, {}).get("decision", "pending")
        reviewed.append(row.model_copy(update={"annotation_status": status}))
    try:
        require_training_ready(reviewed)
    except ValueError as error:
        return {"passed": False, "reason": str(error)}
    return {"passed": True}


def export(destination, originals, repairs, accepted, metadata, inputs):
    dataset = originals + repairs
    statuses = {key: [] for key in (ACCEPTED, REJECTED, UNCERTAIN, CORRECT)}
    for item in dataset:
        statuses[item["automatic"]["status"]].append(item)
    filenames = {
        split + ".jsonl": [row for row in accepted if row["triplet"]["split"] == split]
        for split in ("train", "validation", "test")
    }
    filenames |= {
        "dataset_auto_validated.jsonl": accepted,
        "rejected.jsonl": statuses[REJECTED],
        "uncertain.jsonl": statuses[UNCERTAIN],
        "needs_correction.jsonl": statuses[CORRECT],
        "validation_audit.jsonl": dataset,
        "repairs.jsonl": repairs,
    }
    for name, rows in filenames.items():
        write_records(destination / name, rows)
    report = metadata | {
        "original_verdicts": dict(Counter(row["automatic"]["status"] for row in originals)),
        "all_verdicts": {key: len(value) for key, value in statuses.items()},
    }
    dump(destination / "validation_report.json", report)
    manifest = {
        "protocol": "e32-auto-v1",
        "input_sha256": {name: sha256_file(path) for name, path in inputs.items()},
        "e31_sha256": sha256_file(GOLD),
        "model": report["model"],
        "index_sha256": report["index_sha256"],
        "files": {
            name: {"sha256": sha256_file(destination / name), "rows": len(rows)}
            for name, rows in filenames.items()
        },
    }
    manifest["files"]["validation_report.json"] = {
        "sha256": sha256_file(destination / "validation_report.json"),
    }
    dump(destination / "manifest.json", manifest)
    return report
