import csv
import io
import sqlite3

import pytest
from eval.reranker import prevalidate
from eval.reranker.dataset_schema import triplet_id, write_jsonl
from eval.reranker.mine_hard_negatives import Evidence
from eval.reranker.prevalidate import (
    ACCEPT,
    REJECT,
    UNCERTAIN,
    Recommendation,
    read_recommendations,
    recommendation_csv,
    recommendation_jsonl,
    statistics,
)
from eval.reranker.review_dataset import Decision, require_training_ready
from eval.reranker.review_store import (
    ReviewStore,
    accepted_jsonl,
    dataset_identity,
    history_csv,
    review_group_id,
    review_groups,
)
from eval.reranker.validate_dataset import CorpusData
from streamlit.testing.v1 import AppTest

from tests.test_reranker_balance_review import candidate


def other_negative(row, number, **updates):
    key = ("neighbour", "v2", number, f"neg-{number}")
    return row.model_copy(
        update={
            "triplet_id": triplet_id(row.question, row.positive_key, key),
            "negative_document_id": key[0],
            "negative_document_version": key[1],
            "negative_page": key[2],
            "negative_element_id": key[3],
            **updates,
        }
    )


def advice(row, verdict=ACCEPT):
    return Recommendation(
        triplet_id=row.triplet_id,
        digest=row.review_digest,
        recommendation=verdict,
        reason="Source synthétique de test.",
        difficulty="strong",
        negative_equipment="other",
    )


def test_groups_require_same_split_question_and_exact_positive():
    first = candidate(1)
    second = other_negative(first, 2)
    changed = other_negative(first, 3, positive_text="Autre texte.")
    test_row = other_negative(first, 4, split="test")
    assert list(review_groups([first, second, changed, test_row]).values()) == [
        [first, second],
        [changed],
        [test_row],
    ]


def test_recommendations_check_anchors_and_reference_without_human_status(tmp_path, monkeypatch):
    row = candidate(1)
    positive = Evidence(
        row.positive_key, row.positive_text, "silex70", row.equipment_family, "text", "native"
    )
    negative = Evidence(
        row.negative_key, row.negative_text, "other", row.equipment_family, "text", "native"
    )
    corpus = CorpusData(
        {positive.key: positive, negative.key: negative},
        {key[:2]: tmp_path / "mock.pdf" for key in (positive.key, negative.key)},
        {},
        {"silex70": "train", "other": "train"},
    )
    monkeypatch.setattr(prevalidate, "source_page", lambda *args: positive.text)
    accept = prevalidate.recommend(row, corpus, {})
    assert accept.recommendation == ACCEPT and "orange" in accept.reason
    assert (
        prevalidate.recommend(
            row.model_copy(update={"negative_rank": 32}), corpus, {}
        ).recommendation
        == REJECT
    )
    conflict = row.model_copy(update={"negative_text": "Autre maquette avec un repère orange."})
    corpus.evidence[negative.key] = Evidence(
        negative.key, conflict.negative_text, "other", negative.family, "text", "native"
    )
    assert prevalidate.recommend(conflict, corpus, {}).recommendation == UNCERTAIN
    assert prevalidate.recommend(row, corpus, {}).recommendation == REJECT
    items = {row.triplet_id: accept}
    output = tmp_path / "recommendations.jsonl"
    output.write_text(recommendation_jsonl(items), encoding="utf-8")
    _, digests = dataset_identity([row])
    assert read_recommendations(output, digests) == items
    assert (
        next(csv.DictReader(io.StringIO(recommendation_csv(items).decode("utf-8-sig"))))[
            "recommendation"
        ]
        == ACCEPT
    )
    assert statistics([row], items, {})["human"]["accepted"] == 0
    assert accepted_jsonl([row], {}) == ""
    with pytest.raises(ValueError, match="revue humaine"):
        require_training_ready([row])
    with pytest.raises(ValueError, match="autre contenu"):
        read_recommendations(output, {row.triplet_id: conflict.review_digest})


def test_migration_preserves_old_rows_and_cursors_with_backup(tmp_path):
    first = candidate(1)
    kit, digests = dataset_identity([first])
    path = tmp_path / "historical.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE decisions (sequence INTEGER PRIMARY KEY, triplet_id TEXT NOT NULL,
                digest TEXT NOT NULL, decision TEXT NOT NULL, reviewer TEXT NOT NULL,
                note TEXT NOT NULL, recorded_at TEXT NOT NULL);
            CREATE TABLE cursors (dataset TEXT PRIMARY KEY, triplet_id TEXT NOT NULL);
        """)
        db.execute("INSERT INTO cursors VALUES (?, ?)", (kit, first.triplet_id))
        db.execute(
            "INSERT INTO decisions VALUES (1, ?, ?, 'accepted', 'Original', '', 'original-time')",
            (first.triplet_id, first.review_digest),
        )
    store = ReviewStore(path)
    assert store.current(kit) == first.triplet_id
    assert store.latest(digests)[first.triplet_id]["recorded_at"] == "original-time"
    assert store.history(digests)[0]["mode"] == "individual"
    (backup,) = tmp_path.glob("*.bak")
    with sqlite3.connect(backup) as db:
        assert db.execute("SELECT recorded_at FROM decisions").fetchone() == ("original-time",)
        assert db.execute("SELECT count(*) FROM pragma_table_info('decisions')").fetchone() == (7,)


def test_grouped_journal_is_atomic_and_keeps_corrections_and_restart(tmp_path):
    first = candidate(1)
    second = other_negative(first, 2)
    dataset, digests = dataset_identity([first, second])
    path = tmp_path / "review.sqlite3"
    store = ReviewStore(path)
    accept = Decision(decision="accepted", reviewer="Fixture", note="")
    with sqlite3.connect(path) as db:
        db.execute(
            f"CREATE TRIGGER simulate_failure BEFORE INSERT ON decisions "
            f"WHEN new.triplet_id = '{second.triplet_id}' "
            "BEGIN SELECT RAISE(ABORT, 'simulated'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="simulated"):
        store.save_many([first, second], accept, dataset, "next", mode="grouped")
    assert not store.history(digests) and not store.current(dataset)
    with sqlite3.connect(path) as db:
        db.execute("DROP TRIGGER simulate_failure")
    with pytest.raises(ValueError, match="un seul groupe"):
        store.save_many([first, candidate(2)], accept, dataset, "next", mode="grouped")
    store.save_many([first, second], accept, dataset, "next", mode="grouped")
    store.save(
        first,
        Decision(decision="rejected", reviewer="Fixture", note="Correction"),
        dataset,
        "resumed",
    )
    fresh = ReviewStore(path)
    assert fresh.current(dataset) == "resumed"
    history = list(
        csv.DictReader(io.StringIO(history_csv(fresh.history(digests)).decode("utf-8-sig")))
    )
    assert [item["mode"] for item in history] == ["grouped", "grouped", "individual"]
    assert {item["group_id"] for item in history} == {review_group_id(first)}
    assert len(accepted_jsonl([first, second], fresh.latest(digests)).splitlines()) == 1


def test_training_gate_checks_threshold_and_coverage_even_after_review():
    rows = [
        candidate(1, split=split, group=split).model_copy(update={"annotation_status": "accepted"})
        for split in ("train", "validation", "test")
    ]
    with pytest.raises(ValueError, match="800"):
        require_training_ready(rows)
    retained = [rows[0]] * 798 + rows[1:]
    assert require_training_ready(retained) == 800
    declined = candidate(3, group="lost").model_copy(update={"annotation_status": "rejected"})
    with pytest.raises(ValueError, match="Couverture"):
        require_training_ready(retained + [declined])
    assert statistics(
        [declined],
        {},
        {
            declined.triplet_id: {"decision": "rejected"},
        },
    )["lost_coverage"] == [["train", declined.equipment_family, "lost"]]


def test_streamlit_recommendations_select_only_then_batch_refusal_and_resume(tmp_path):
    first = candidate(1)
    second = other_negative(first, 2)
    third = other_negative(first, 3)
    following = candidate(2)
    rows = [first, second, third, following]
    dataset, state, recs = [
        tmp_path / name for name in ("data.jsonl", "review.sqlite3", "recs.jsonl")
    ]
    write_jsonl(dataset, rows)
    recs.write_text(
        recommendation_jsonl(
            {row.triplet_id: advice(row, UNCERTAIN if row is third else ACCEPT) for row in rows}
        ),
        encoding="utf-8",
    )
    script = (
        "from pathlib import Path\nfrom eval.reranker.review_app import render\n"
        f"render(Path({str(dataset)!r}), Path({str(state)!r}), Path({str(recs)!r}))"
    )

    def button(view, label):
        return next(item for item in view.button if item.label == label)

    app = AppTest.from_string(script).run()
    assert not app.exception and len(app.checkbox) == 3
    assert button(app, "Refuser la sélection").disabled
    button(app, "Sélectionner les candidats recommandés").click().run()
    assert [item.value for item in app.checkbox] == [True, True, False]
    store = ReviewStore(state)
    _, digests = dataset_identity(rows)
    assert not store.history(digests)
    button(app, "Désélectionner tous les candidats").click().run()
    assert not any(item.value for item in app.checkbox)
    button(app, "Sélectionner les candidats recommandés").click().run()
    app.text_input[0].set_value("Fixture")
    app.text_area[0].set_value("Sources différentes")
    button(app, "Refuser la sélection").click().run()
    assert not app.exception and app.success
    assert [event["decision"] for event in store.history(digests)] == ["rejected", "rejected"]
    button(app, "Groupe suivant").click().run()
    fresh = AppTest.from_string(script).run()
    assert not fresh.exception and following.question in [
        heading.value for heading in fresh.subheader
    ]
    assert len(fresh.checkbox) == 1 and not fresh.checkbox[0].value
