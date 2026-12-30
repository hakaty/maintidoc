import csv
import io
import sqlite3

import pytest
from eval.reranker.balance_dataset import CATALOG, read_extension, render_extension, select_lot
from eval.reranker.dataset_schema import Triplet, triplet_id, write_jsonl
from eval.reranker.review_dataset import Decision, import_review
from eval.reranker.review_store import ReviewStore, accepted_jsonl, dataset_identity, decision_csv
from eval.reranker.validate_dataset import frozen_partition
from streamlit.testing.v1 import AppTest


def candidate(number, *, split="train", group="silex70"):
    question = f"Quelle indication pédagogique figure sur la fiche {number} ?"
    positive = ("fixture", "v1", 1, f"pos-{number}")
    negative = ("other", "v1", 1, f"neg-{number}")
    return Triplet(
        triplet_id=triplet_id(question, positive, negative),
        question=question,
        positive_text="Fiche fictive. Repère orange.",
        positive_document_id=positive[0],
        positive_document_version=positive[1],
        positive_page=1,
        positive_element_id=positive[-1],
        negative_text="Une maquette différente.",
        negative_document_id=negative[0],
        negative_document_version=negative[1],
        negative_page=1,
        negative_element_id=negative[-1],
        equipment_family="industrial_compressors",
        equipment_group_id=group,
        category="technical",
        negative_type="other_model",
        split=split,
        answer_anchors=["repère orange"],
        negative_rank=2,
        negative_reason="Fixture de test.",
    )


def test_extension_is_deterministic_under_fifty_editions(tmp_path):
    items = read_extension(CATALOG)
    first, combined, extra, seeds = render_extension(items, tmp_path / "one")
    second, *_ = render_extension(items, tmp_path / "two")
    assert first == second
    assert len(first.documents) == 14 and len(combined.documents) == 50 and len(seeds) == 62
    assert not (set(extra) & set(frozen_partition()))
    assert set(extra.values()) == {"train", "validation"}


def test_extension_rejects_historical_test_equipment(tmp_path):
    items = read_extension(CATALOG)
    items[0]["equipment"] = "azur40"
    with pytest.raises(ValueError, match="réserve"):
        render_extension(items, tmp_path / "invalid")


def test_selection_uses_only_original_test_and_does_not_edit_it():
    mined = [candidate(i) for i in range(14)]
    mined += [candidate(i + 100, split="validation", group="brume90") for i in range(6)]
    originals = [
        candidate(i + 200, split="test", group=group)
        for i, group in enumerate(["azur40"] * 7 + ["nectar41"] * 4)
    ]
    historical = [row.model_dump() for row in originals]
    lot = select_lot(mined, originals, 17)
    assert lot == select_lot(list(reversed(mined)), list(reversed(originals)), 17)
    assert [row.split for row in lot].count("train") == 14
    assert [row.split for row in lot].count("validation") == 3
    selected = [row for row in lot if row.split == "test"]
    assert len(selected) == 3 and all(row in originals for row in selected)
    assert {row.equipment_group_id for row in selected} == {"azur40", "nectar41"}
    assert historical == [row.model_dump() for row in originals]


def test_journal_resumes_and_filters_changed_content(tmp_path):
    first, second = candidate(1), candidate(2)
    rows = [first, second]
    dataset, digests = dataset_identity(rows)
    path = tmp_path / "review.sqlite3"
    store = ReviewStore(path)
    assert not store.latest(digests)
    store.save(
        first, Decision(decision="accepted", reviewer="test", note=""), dataset, second.triplet_id
    )
    restarted = ReviewStore(path)
    assert restarted.current(dataset) == second.triplet_id
    assert list(restarted.latest(digests)) == [first.triplet_id]
    altered = first.model_copy(update={"negative_text": "Contenu modifié."})
    updated, revised = dataset_identity([altered, second])
    assert updated != dataset and not restarted.latest(revised) and not restarted.current(updated)


def test_export_includes_only_accepted_and_preserves_review_sheet(tmp_path):
    rows = [candidate(i) for i in range(3)]
    dataset, digests = dataset_identity(rows)
    store = ReviewStore(tmp_path / "state.sqlite3")
    for row, status in zip(rows[:2], ("accepted", "needs_correction"), strict=True):
        store.save(
            row,
            Decision(decision=status, reviewer="test", note="Fixture"),
            dataset,
            rows[-1].triplet_id,
        )
    decisions = store.latest(digests)
    exported = accepted_jsonl(rows, decisions)
    accepted = Triplet.model_validate_json(exported.strip())
    assert accepted.triplet_id == rows[0].triplet_id and accepted.annotation_status == "accepted"
    data = decision_csv(rows, decisions)
    sheet = tmp_path / "review.csv"
    sheet.write_bytes(data)
    reviewed = import_review(sheet, rows)
    assert [row.annotation_status for row in reviewed] == [
        "accepted",
        "needs_correction",
        "pending",
    ]
    assert next(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))["reviewer"] == "test"


def test_streamlit_decisions_and_restart_on_isolated_fixture(tmp_path):
    rows = [candidate(i) for i in range(4)]
    dataset, state = tmp_path / "data.jsonl", tmp_path / "state.sqlite3"
    write_jsonl(dataset, rows)
    script = (
        "from pathlib import Path\n"
        "from eval.reranker.review_app import render\n"
        f"render(Path({str(dataset)!r}), Path({str(state)!r}))"
    )
    app = AppTest.from_string(script).run()
    assert not app.exception
    def button(view, label):
        return next(item for item in view.button if item.label == label)
    button(app, "Refuser").click().run()
    assert app.error and not app.exception
    app.text_input[0].set_value("Fixture de test")
    button(app, "Accepter").click().run()
    assert not app.exception and app.success
    for label in ("Refuser", "Corriger"):
        app.text_area[0].set_value("Cas de test isolé")
        button(app, label).click().run()
        assert not app.exception and app.success
    fresh = AppTest.from_string(script).run()
    assert not fresh.exception
    assert any(rows[3].question == heading.value for heading in fresh.subheader)
    assert [metric.value for metric in fresh.metric] == ["1", "1", "1", "1"]
    with sqlite3.connect(state) as db:
        assert db.execute("SELECT count(*) FROM decisions").fetchone() == (3,)
