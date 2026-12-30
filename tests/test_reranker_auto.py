import json
import sqlite3

import pymupdf
import pytest
from eval.reranker import auto_dataset
from eval.reranker.auto_exports import export, human_gate, read_human_snapshot
from eval.reranker.auto_judge import Judgment, SourceAudit, decode_batch
from eval.reranker.auto_resolution import (
    ACCEPTED,
    CORRECT,
    REJECTED,
    UNCERTAIN,
    alternatives,
    assess,
    readiness,
    record,
    replace_negative,
    replace_positive,
)
from eval.reranker.dataset_schema import write_jsonl
from eval.reranker.mine_hard_negatives import Evidence
from eval.reranker.validate_dataset import CorpusData

from tests.test_reranker_balance_review import candidate


@pytest.fixture
def audited(tmp_path):
    row = candidate(1)
    positive = Evidence(
        row.positive_key,
        row.positive_text,
        "silex70",
        row.equipment_family,
        "text",
        "native",
    )
    negative = Evidence(
        row.negative_key,
        row.negative_text,
        "another",
        row.equipment_family,
        "text",
        "native",
    )
    spare = Evidence(
        ("spare", "v2", 1, "n"),
        "Maquette de couleur bleue.",
        "another",
        row.equipment_family,
        "text",
        "native",
    )
    evidence = {item.key: item for item in (positive, negative, spare)}
    pdfs = {}
    for number, item in enumerate(evidence.values()):
        path = tmp_path / f"{number}.pdf"
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((30, 50), item.text, fontsize=12)
            pdf.save(path)
        pdfs[item.key[:2]] = path
    corpus = CorpusData(evidence, pdfs, {}, {"silex70": "train", "another": "train"})
    return row, SourceAudit(corpus), spare


@pytest.fixture
def positive_vote():
    return Judgment(positive="P", quote="Repère orange", negative="H")


def test_strict_ollama_output_checks_group_labels_and_cardinality():
    payload = {"g1": {"positive": "P", "quote": "orange", "negatives": ["H", "F"]}}
    assert decode_batch(json.dumps(payload), [2]).groups[0].negatives == "HF"
    with pytest.raises(ValueError, match="nombre"):
        decode_batch(json.dumps(payload), [1])
    with pytest.raises(ValueError, match="groupes"):
        decode_batch(json.dumps({"g2": payload["g1"]}), [2])
    payload["g1"]["negatives"][1] = "AUTO_ACCEPTED"
    with pytest.raises(ValueError, match="invalide"):
        decode_batch(json.dumps(payload), [2])


def test_pdf_determinism_checks_real_text_and_excludes_forged_quote(audited, positive_vote):
    row, audit, _ = audited
    assert SourceAudit(audit.corpus).check(row) is None and audit.check(row) is None
    assert assess(row, None, positive_vote, None, audit, second_required=False).status == ACCEPTED
    forged = positive_vote.model_copy(update={"quote": "Un repère orange introuvable"})
    assert assess(row, None, forged, None, audit, second_required=False).status == UNCERTAIN
    assert audit.check(row.model_copy(update={"positive_text": "Faux contenu."})) == "reference"


@pytest.mark.parametrize(
    ("negative", "status"),
    [
        ("H", ACCEPTED),
        ("F", CORRECT),
        ("E", REJECTED),
        ("U", UNCERTAIN),
        ("C", UNCERTAIN),
    ],
)
def test_doubtful_votes_require_independent_agreement(audited, positive_vote, negative, status):
    row, audit, _ = audited
    vote = positive_vote.model_copy(update={"negative": negative})
    assert assess(row, None, vote, vote, audit, second_required=True).status == status
    assert assess(row, None, vote, None, audit, second_required=True).status == UNCERTAIN
    if negative != "H":
        assert (
            assess(row, None, vote, positive_vote, audit, second_required=True).status == UNCERTAIN
        )


def test_repairs_use_indexed_sources_keep_split_and_refuse_false_negative(audited, positive_vote):
    row, audit, spare = audited
    candidate = replace_negative(row, spare, 3, audit, set())
    assert candidate is not None and candidate.negative_key == spare.key
    assert candidate.split == row.split and candidate.triplet_id != row.triplet_id
    assert (
        replace_negative(row.model_copy(update={"split": "test"}), spare, 3, audit, set()) is None
    )
    assert replace_negative(row, spare, 3, audit, {spare.key}) is None
    altered = Evidence(
        spare.key, "Repère orange à conserver.", spare.equipment, spare.family, "text", "native"
    )
    audit.corpus.evidence[spare.key] = altered
    assert replace_negative(row, altered, 3, audit, set()) is None
    audit.corpus.evidence[spare.key] = spare
    audit.corpus.partition[spare.equipment] = "validation"
    assert replace_negative(row, spare, 3, audit, set()) is None
    audit.corpus.partition[spare.equipment] = "train"
    result = assess(row, None, positive_vote, None, audit, second_required=True)
    proposed, origins = alternatives(
        [row],
        {row.triplet_id: result},
        {row.triplet_id: positive_vote},
        {},
        audit,
        set(),
        lambda _: [spare.key],
    )
    assert [item.negative_key for item in proposed] == [spare.key]
    assert origins == {proposed[0].triplet_id: row.triplet_id}


def test_human_snapshot_is_read_only_and_requires_digest(tmp_path, audited, positive_vote):
    row, audit, _ = audited
    path = tmp_path / "review.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript(
            "CREATE TABLE decisions (sequence INTEGER, triplet_id TEXT, "
            "digest TEXT, decision TEXT);"
        )
        db.executemany(
            "INSERT INTO decisions VALUES (?,?,?,?)",
            [
                (1, row.triplet_id, row.review_digest, "rejected"),
                (2, row.triplet_id, row.review_digest, "accepted"),
            ],
        )
    before = path.read_bytes()
    human = read_human_snapshot(path, {row.triplet_id: row.review_digest})
    assert read_human_snapshot(path, {row.triplet_id: "changed"}) == {}
    result = assess(row, None, positive_vote, None, audit, second_required=False)
    output = record(row, result, audit, positive_vote, None, human)
    assert output["human"] == {"status": "accepted", "provenance": "sqlite_snapshot"}
    assert output["triplet"]["annotation_status"] == "pending"
    assert path.read_bytes() == before


def test_positive_repair_checks_the_original_model_edition_and_pdf(audited):
    row, audit, _ = audited
    key = (*row.positive_key[:3], "alternate")
    item = Evidence(key, "Repère orange.", "silex70", row.equipment_family, "text", "native")
    audit.corpus.evidence[key] = item
    correction = replace_positive(row, item, audit, set())
    assert correction is not None and correction.positive_key == key
    assert correction.negative_key == row.negative_key and correction.question == row.question
    assert replace_positive(row, item, audit, {key}) is None
    assert replace_positive(row.model_copy(update={"split": "test"}), item, audit, set()) is None


def test_table_fallback_checks_adjacent_cells_in_source_pdf(tmp_path, audited):
    row, audit, _ = audited
    key = ("sheet", "v1", 1, "row-valid")
    path = tmp_path / "table.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for i, cell in enumerate(("Type", "Code", "Pompe", "R-20")):
            page.insert_text((40, 30 * (i + 1)), cell)
        pdf.save(path)
    audit.corpus.pdfs[key[:2]] = path
    good = Evidence(
        key, "Type||Code\nPompe||R-20", "silex70", row.equipment_family, "table_row", "native"
    )
    assert audit.verified(good) and key in audit.table_text_fallbacks
    bad = Evidence(
        (*key[:3], "row-bad"),
        "Type||Code\nR-20||Pompe",
        "silex70",
        row.equipment_family,
        "table_row",
        "native",
    )
    assert not audit.verified(bad)


def test_exports_keep_human_gate_independent_and_include_all_output_files(
    tmp_path, audited, positive_vote
):
    row, audit, _ = audited
    result = assess(row, None, positive_vote, None, audit, second_required=False)
    item = record(row, result, audit, positive_vote, None, {})
    gate = readiness([row], [row], {"validated": 1, "checks": {"fuites": 0}})
    assert not gate["technical_experimental_ready"] and not human_gate([row], {})["passed"]
    report = export(tmp_path, [item], [], [item], {"model": {}, "index_sha256": "fixture"}, {})
    assert report["original_verdicts"] == {ACCEPTED: 1}
    match = json.loads((tmp_path / "train.jsonl").read_text(encoding="utf-8"))
    assert match["human"]["status"] == "pending" and match["automatic"]["status"] == ACCEPTED
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"]["test.jsonl"]["rows"] == 0
    assert manifest["files"]["dataset_auto_validated.jsonl"]["rows"] == 1


def test_protected_test_bank_keeps_exact_triplet(tmp_path, monkeypatch):
    test_row = candidate(4, split="test", group="azur40")
    current, historical = tmp_path / "current.jsonl", tmp_path / "history.jsonl"
    write_jsonl(current, [test_row])
    write_jsonl(historical, [test_row])
    monkeypatch.setattr(auto_dataset, "CANDIDATES_SHA", auto_dataset.sha256_file(current))
    monkeypatch.setattr(auto_dataset, "INITIAL_SHA", auto_dataset.sha256_file(historical))
    from argparse import Namespace

    assert auto_dataset.read_inputs(Namespace(dataset=current, historical=historical))[0] == [
        test_row
    ]
    tweaked = tmp_path / "changed.jsonl"
    write_jsonl(tweaked, [test_row.model_copy(update={"negative_text": "Texte différent."})])
    monkeypatch.setattr(auto_dataset, "CANDIDATES_SHA", auto_dataset.sha256_file(tweaked))
    with pytest.raises(ValueError, match="banque historique"):
        auto_dataset.read_inputs(Namespace(dataset=tweaked, historical=historical))
