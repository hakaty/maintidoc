"""Durable, local review decisions linked to the exact triplet shown."""

import csv
import io
import sqlite3
from contextlib import closing
from pathlib import Path

from eval.reranker.dataset_schema import Triplet, fingerprint
from eval.reranker.review_dataset import FIELDS, Decision, spreadsheet_cell, worksheet_row


class ReviewStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS decisions (
                    sequence INTEGER PRIMARY KEY,
                    triplet_id TEXT NOT NULL,
                    digest TEXT NOT NULL,
                    decision TEXT NOT NULL CHECK (
                        decision IN ('accepted', 'rejected', 'needs_correction')
                    ),
                    reviewer TEXT NOT NULL,
                    note TEXT NOT NULL,
                    recorded_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                CREATE INDEX IF NOT EXISTS decisions_lookup
                    ON decisions (triplet_id, digest, sequence);
                CREATE TABLE IF NOT EXISTS cursors (
                    dataset TEXT PRIMARY KEY,
                    triplet_id TEXT NOT NULL
                );
            """)

    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _remember(db, dataset: str, triplet_id: str) -> None:
        db.execute(
            "INSERT INTO cursors VALUES (?, ?) ON CONFLICT(dataset) "
            "DO UPDATE SET triplet_id = excluded.triplet_id",
            (dataset, triplet_id),
        )

    def remember(self, dataset: str, triplet_id: str) -> None:
        with closing(self.connect()) as db, db:
            self._remember(db, dataset, triplet_id)

    def current(self, dataset: str) -> str | None:
        with closing(self.connect()) as db:
            found = db.execute(
                "SELECT triplet_id FROM cursors WHERE dataset = ?", (dataset,)
            ).fetchone()
        return found["triplet_id"] if found else None

    def save(self, row: Triplet, decision: Decision, dataset: str, resume_id: str) -> None:
        decision = Decision.model_validate(decision.model_dump())
        if decision.decision == "pending":
            raise ValueError("Choisir une décision explicite.")
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT INTO decisions (triplet_id, digest, decision, reviewer, note) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    row.triplet_id,
                    row.review_digest,
                    decision.decision,
                    decision.reviewer,
                    decision.note,
                ),
            )
            self._remember(db, dataset, resume_id)

    def latest(self, digests: dict[str, str]) -> dict[str, dict]:
        with closing(self.connect()) as db:
            decisions = db.execute("""
                SELECT * FROM decisions WHERE sequence IN (
                    SELECT max(sequence) FROM decisions GROUP BY triplet_id, digest
                )
            """).fetchall()
        return {
            row["triplet_id"]: dict(row)
            for row in decisions
            if digests.get(row["triplet_id"]) == row["digest"]
        }


def dataset_identity(rows: list[Triplet]) -> tuple[str, dict[str, str]]:
    digests = {}
    for row in rows:
        if row.annotation_status != "pending" or row.triplet_id in digests:
            raise ValueError("Utiliser un JSONL candidat en attente, sans identifiant en double.")
        digests[row.triplet_id] = row.review_digest
    if not digests:
        raise ValueError("Le lot de candidats est vide.")
    return fingerprint(digests), digests


def accepted_jsonl(rows: list[Triplet], decisions: dict[str, dict]) -> str:
    return "".join(
        row.model_copy(update={"annotation_status": "accepted"}).model_dump_json() + "\n"
        for row in rows
        if decisions.get(row.triplet_id, {}).get("decision") == "accepted"
    )


def decision_csv(rows: list[Triplet], decisions: dict[str, dict]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=FIELDS)
    writer.writeheader()
    for row in rows:
        decision = decisions.get(row.triplet_id, {})
        writer.writerow(
            worksheet_row(row)
            | {
                "decision": decision.get("decision", "pending"),
                "reviewer": spreadsheet_cell(decision.get("reviewer", "")),
                "note": spreadsheet_cell(decision.get("note", "")),
            }
        )
    return output.getvalue().encode("utf-8-sig")
