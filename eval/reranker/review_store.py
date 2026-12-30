"""Durable, local review decisions linked to the exact triplet shown."""

import csv
import io
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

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
                    recorded_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                    mode TEXT NOT NULL DEFAULT 'individual',
                    group_id TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS decisions_lookup
                    ON decisions (triplet_id, digest, sequence);
                CREATE TABLE IF NOT EXISTS cursors (
                    dataset TEXT PRIMARY KEY,
                    triplet_id TEXT NOT NULL
                );
            """)
            db.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(decisions)")}
            if not {"mode", "group_id"} <= columns:
                backup = path.with_name(f"{path.name}.before-grouped-{uuid4().hex[:8]}.bak")
                with closing(self.connect()) as source, closing(sqlite3.connect(backup)) as target:
                    source.backup(target)
                    if target.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                        raise sqlite3.DatabaseError("La sauvegarde SQLite n’est pas intègre.")
                if "mode" not in columns:
                    db.execute(
                        "ALTER TABLE decisions ADD COLUMN mode TEXT NOT NULL DEFAULT 'individual'"
                    )
                if "group_id" not in columns:
                    db.execute("ALTER TABLE decisions ADD COLUMN group_id TEXT NOT NULL DEFAULT ''")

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
        self.save_many([row], decision, dataset, resume_id, mode="individual")

    def save_many(
        self,
        rows: list[Triplet],
        decision: Decision,
        dataset: str,
        resume_id: str,
        *,
        mode: str,
    ) -> None:
        decision = Decision.model_validate(decision.model_dump())
        if decision.decision == "pending":
            raise ValueError("Choisir une décision explicite.")
        groups = {review_group_id(row) for row in rows}
        if (
            len(groups) != 1
            or len({row.triplet_id for row in rows}) != len(rows)
            or mode not in {"individual", "grouped"}
            or (mode == "individual" and len(rows) != 1)
        ):
            raise ValueError("La sélection doit appartenir à un seul groupe et être sans doublon.")
        group_id = groups.pop()
        with closing(self.connect()) as db, db:
            db.executemany(
                "INSERT INTO decisions (triplet_id, digest, decision, "
                "reviewer, note, mode, group_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        row.triplet_id,
                        row.review_digest,
                        decision.decision,
                        decision.reviewer,
                        decision.note,
                        mode,
                        group_id,
                    )
                    for row in rows
                ],
            )
            self._remember(db, dataset, resume_id)

    def history(self, digests: dict[str, str]) -> list[dict]:
        with closing(self.connect()) as db:
            return [
                dict(row)
                for row in db.execute("SELECT * FROM decisions ORDER BY sequence")
                if digests.get(row["triplet_id"]) == row["digest"]
            ]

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


def review_group_id(row: Triplet) -> str:
    return (
        "question-"
        + fingerprint([row.split, row.question, row.positive_key, row.positive_text])[:24]
    )


def review_groups(rows: list[Triplet]) -> dict[str, list[Triplet]]:
    groups: dict[str, list[Triplet]] = {}
    for row in rows:
        groups.setdefault(review_group_id(row), []).append(row)
    return groups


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


def history_csv(history: list[dict]) -> bytes:
    output = io.StringIO(newline="")
    fields = (
        "sequence",
        "triplet_id",
        "digest",
        "decision",
        "reviewer",
        "note",
        "recorded_at",
        "mode",
        "group_id",
    )
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for item in history:
        writer.writerow({key: spreadsheet_cell(str(item[key])) for key in fields})
    return output.getvalue().encode("utf-8-sig")
