"""Export the review worksheet, import decisions, and block unreviewed data."""

import argparse
import csv
from html import escape
from pathlib import Path

from pydantic import BaseModel, ConfigDict, model_validator

from eval.reranker.dataset_schema import Status, Triplet, read_jsonl, write_jsonl
from eval.reranker.validate_dataset import (
    index_arguments,
    load_review_corpus,
    lot_arguments,
    validate,
)

READ_ONLY = (
    "triplet_id",
    "review_digest",
    "split",
    "question",
    "positive_reference",
    "positive_text",
    "negative_reference",
    "negative_text",
    "negative_reason",
    "negative_rank",
    "answer_anchors",
)
FIELDS = (*READ_ONLY, "decision", "reviewer", "note")


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    decision: Status
    reviewer: str
    note: str

    @model_validator(mode="after")
    def complete(self):
        if self.decision != "pending" and not self.reviewer:
            raise ValueError("Une décision doit indiquer le nom ou le code du relecteur.")
        if self.decision in {"rejected", "needs_correction"} and not self.note:
            raise ValueError("Une correction ou un refus doit être motivé.")
        return self


def reference(key: tuple[str, str, int, str]) -> str:
    doc, version, page, element = key
    return f"{doc} · {version} · page {page} · {element}"


def spreadsheet_cell(text: str) -> str:
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def worksheet_row(row: Triplet) -> dict[str, str]:
    values = (
        row.triplet_id,
        row.review_digest,
        row.split,
        row.question,
        reference(row.positive_key),
        row.positive_text,
        reference(row.negative_key),
        row.negative_text,
        row.negative_reason,
        str(row.negative_rank),
        " / ".join(row.answer_anchors),
    )
    return dict(zip(READ_ONLY, map(spreadsheet_cell, values), strict=True))


def export_review(path: Path, rows: list[Triplet]) -> None:
    if any(row.annotation_status != "pending" for row in rows):
        raise ValueError("Exporter la feuille à partir des candidats en attente.")
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(
            worksheet_row(row)
            | {
                "decision": "pending",
                "reviewer": "",
                "note": "",
            }
            for row in rows
        )


def import_review(path: Path, candidates: list[Triplet]) -> list[Triplet]:
    known = {row.triplet_id: row for row in candidates}
    if len(known) != len(candidates) or any(
        row.annotation_status != "pending" for row in candidates
    ):
        raise ValueError("Import réservé au dataset candidat en attente, sans doublon.")
    decisions = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or []) != FIELDS:
            raise ValueError("Colonnes de revue incorrectes.")
        for fields in reader:
            identifier = fields["triplet_id"]
            if identifier not in known or identifier in decisions or None in fields:
                raise ValueError("Identifiant absent, dupliqué ou ligne de revue mal formée.")
            if {key: fields[key] for key in READ_ONLY} != worksheet_row(known[identifier]):
                raise ValueError("Une colonne de référence ou un passage a été modifié.")
            decisions[identifier] = Decision.model_validate(
                {key: fields[key] for key in ("decision", "reviewer", "note")}
            ).decision
    if set(decisions) != set(known):
        raise ValueError("La feuille de revue ne couvre pas le dataset candidat.")
    return [
        row.model_copy(update={"annotation_status": decisions[row.triplet_id]})
        for row in candidates
    ]


def require_accepted(rows: list[Triplet]) -> None:
    if not rows or any(row.annotation_status != "accepted" for row in rows):
        raise ValueError("Chaque triplet retenu doit être accepté après revue humaine.")


def coverage_key(row: Triplet) -> tuple[str, str, str]:
    return row.split, row.equipment_family, row.equipment_group_id


def require_training_ready(reviewed: list[Triplet]) -> int:
    retained = [row for row in reviewed if row.annotation_status != "rejected"]
    require_accepted(retained)
    if not 800 <= len(retained) <= 1500:
        raise ValueError("Il faut entre 800 et 1 500 triplets acceptés.")
    if {row.split for row in retained} != {"train", "validation", "test"} or (
        {coverage_key(row) for row in retained} != {coverage_key(row) for row in reviewed}
    ):
        raise ValueError("Couverture incomplète des ensembles, familles ou équipements.")
    return len(retained)


def preview(row: Triplet) -> str:
    example = worksheet_row(row)
    parts = []
    for prefix, label in (("positive", "Passage positif"), ("negative", "Négatif candidat")):
        location = escape(example[prefix + "_reference"])
        parts.append(
            f'<section><h2>{label}</h2><p class="source">{location}</p>'
            f"<p>{escape(example[prefix + '_text'])}</p></section>"
        )
    return """<!doctype html><html lang="fr"><meta charset="utf-8"><style>
body {margin:0; background:#ebf0f6; color:#172c46; font:16px system-ui,sans-serif;}
main {background:white; padding:30px 38px; margin:auto;}
h1 {font-size:27px} h2 {font-size:18px} section {padding:10px 16px; background:#eef4fa;}
.pair {display:grid;grid-template-columns:1fr 1fr;gap:18px}
.source {font:14px monospace; overflow-wrap:anywhere}
</style><title>MaintiDoc · Revue E3.2</title><main>
<p>MAINTIDOC · E3.2 · REVUE DOCUMENTAIRE</p>""" + (
        f"<h1>{escape(row.question)}</h1>"
        f"<p>{escape(row.triplet_id)} · {escape(row.split)} · {escape(row.annotation_status)}</p>"
        f'<div class="pair">{"".join(parts)}</div>'
        f"<p>Motif de sélection · {escape(row.negative_reason)} "
        f"Rang hybride {row.negative_rank}.</p>"
        f"<p>Indices à vérifier · {escape(example['answer_anchors'])}</p>"
        '<p>Dans la feuille locale <a href="review.csv">review.csv</a>, choisir '
        "<code>accepted</code>, <code>rejected</code> ou <code>needs_correction</code>. "
        "Renseigner le relecteur. Motiver les refus et demandes de correction.</p></main></html>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Revue humaine du dataset E3.2.")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("export", "preview", "import", "check-training"):
        sub = commands.add_parser(command)
        sub.add_argument("dataset", type=Path)
        if command in {"import", "check-training"}:
            index_arguments(sub)
            lot_arguments(sub)
            sub.add_argument("worksheet", type=Path)
        if command == "preview":
            sub.add_argument("--id", required=True)
        if command != "check-training":
            sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates = read_jsonl(args.dataset)
    if args.command == "export":
        export_review(args.output, candidates)
    elif args.command == "preview":
        match = next((row for row in candidates if row.triplet_id == args.id), None)
        if match is None:
            parser.error("Triplet introuvable.")
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(preview(match))
    else:
        reviewed = import_review(args.worksheet, candidates)
        validate(reviewed, load_review_corpus(args))
        if args.command == "import":
            write_jsonl(args.output, reviewed)
        else:
            count = require_training_ready(reviewed)
            print(f"{count} triplets acceptés. Aucun entraînement lancé.")


if __name__ == "__main__":
    main()
