import json
import sqlite3
from argparse import Namespace

import pytest
from eval.reranker import train_reranker as train
from eval.reranker.benchmark_gpu import durations, summarize
from eval.reranker.dataset_schema import Triplet
from eval.reranker.ranking_validation import known_metrics, validation_plan
from eval.reranker.training_batches import pack_batches
from eval.reranker.training_safety import (
    CHECKPOINT_FILES,
    CONTRACT_FILE,
    enforce_mode,
    load_approval_inventory,
    require_checkpoint,
    require_human_approval,
    verify_frozen_boundaries,
)

from app.corpus.manifest import sha256_file
from tests.test_reranker_train import make_dataset, make_fake_model, make_profile, make_row


@pytest.mark.parametrize("value", [-1, 0, 11, None, True, "1", 1.0])
def test_probe_rejects_invalid_steps(value):
    profile = {"authorization": {"start_training": True}}
    with pytest.raises(ValueError):
        enforce_mode(profile, Namespace(max_steps=value, probe=True))


@pytest.mark.parametrize("value", [1, 10])
def test_probe_requires_intent_and_disallows_resume(value, tmp_path):
    profile = {"authorization": {"start_training": False}}
    assert enforce_mode(profile, Namespace(max_steps=value, probe=True))
    with pytest.raises(ValueError, match="explicite"):
        enforce_mode(profile, Namespace(max_steps=value, probe=False))
    with pytest.raises(ValueError, match="checkpoint"):
        enforce_mode(profile, Namespace(max_steps=value, probe=True, resume=tmp_path))


def test_full_mode_rejects_unapproved_or_disabled_human_gate(tmp_path):
    approval = tmp_path / "fixture.txt"
    approval.write_text("synthetic fixture", encoding="utf-8")
    profile = {
        "dataset": {},
        "authorization": {
            "start_training": True,
            "honor_existing_human_gate": True,
            "professor_approval_sha256": sha256_file(approval),
        },
    }
    args = Namespace(max_steps=11, probe=False, professor_approval=approval)
    assert enforce_mode(profile, args) is False
    with pytest.raises(train.ProfessorApprovalRequiredError):
        enforce_mode(profile, Namespace(max_steps=11, probe=False, professor_approval=None))
    approval.write_text("changed fixture", encoding="utf-8")
    with pytest.raises(train.ProfessorApprovalRequiredError, match="empreinte"):
        enforce_mode(profile, args)
    profile["authorization"]["honor_existing_human_gate"] = False
    with pytest.raises(train.ProfessorApprovalRequiredError, match="humain"):
        enforce_mode(profile, args)


def test_missing_and_incoherent_manifests_and_reserved_alias(tmp_path):
    with pytest.raises(ValueError, match="Manifeste"):
        train.read_manifest({"dataset": {"manifest": str(tmp_path / "missing.json")}})
    data, manifest, source, validation, heldout = make_dataset(tmp_path)
    invalid = data / "invalid.json"
    invalid.write_text("{}", encoding="utf-8")
    profile = {
        "dataset": {
            "manifest": str(invalid),
            "train": str(source),
            "validation": str(validation),
            "test": str(heldout),
            "test_used_for_selection": False,
        }
    }
    with pytest.raises(ValueError, match="Manifeste"):
        train.read_manifest(profile)
    alias = data / "alias.jsonl"
    import os

    os.link(heldout, alias)
    profile["dataset"]["manifest"] = str(manifest)
    profile["dataset"]["train"] = str(alias)
    with pytest.raises(train.TestSplitRefusedError):
        train.load_allowed_split(profile, train.read_manifest(profile), "train")


def test_human_gate_verifies_800_distinct_content_digests(tmp_path):
    records = [
        make_row(f"Question de formation numero {i} avec indice ?", f"merle{i}", f"pigeon{i}")
        for i in range(800)
    ]
    triplets = [Triplet.model_validate(item["triplet"]) for item in records]
    dbfile = tmp_path / "review.sqlite3"
    profile = {"dataset": {}, "authorization": {"review_journals": [str(dbfile)]}}

    def add(triplet):
        with sqlite3.connect(dbfile) as db:
            db.execute(
                "INSERT INTO decisions (triplet_id,digest,decision) VALUES (?,?,'accepted')",
                (triplet.triplet_id, triplet.review_digest),
            )

    with sqlite3.connect(dbfile) as db:
        db.execute(
            "CREATE TABLE decisions (sequence INTEGER PRIMARY KEY, "
            "triplet_id TEXT, digest TEXT, decision TEXT)"
        )
    for row in triplets[:-1]:
        add(row)
    add(triplets[0])
    records[-1]["human"] = {"status": "accepted", "provenance": "recommendation"}
    with pytest.raises(train.ProfessorApprovalRequiredError, match="799"):
        require_human_approval(profile, records)
    add(triplets[-1])
    require_human_approval(profile, records)
    records[-1]["triplet"]["positive_text"] += " Contenu corrigé."
    with pytest.raises(train.ProfessorApprovalRequiredError, match="799"):
        require_human_approval(profile, records)


def test_document_partition_refuses_a_relabelled_held_out_edition():
    good = make_row("Quelle fiche indique la référence de cette maquette ?", "source", "leurre")
    verify_frozen_boundaries([good])
    good["triplet"]["negative_document_id"] = "pumps_manual_azur40"
    with pytest.raises(ValueError, match="partition"):
        verify_frozen_boundaries([good])


def test_approval_inventory_verifies_only_bound_metadata(tmp_path, monkeypatch):
    from eval.reranker import training_safety

    _, manifest, _, _, heldout = make_dataset(tmp_path)
    inventory = tmp_path / "review_inventory.json"
    payload = {
        "manifest_sha256": sha256_file(manifest),
        "test_sha256": json.loads(manifest.read_text(encoding="utf-8"))["files"]["test.jsonl"],
        "review_digests": {"e32-" + "1" * 24: "a" * 64},
    }
    inventory.write_text(json.dumps(payload), encoding="utf-8")
    profile = {
        "dataset": {"manifest": str(manifest), "test": str(heldout)},
        "authorization": {
            "review_inventory": {
                "path": str(inventory),
                "sha256": sha256_file(inventory),
            }
        },
    }

    def checked_sha(path):
        assert path != heldout
        return sha256_file(path)

    monkeypatch.setattr(training_safety, "sha256_file", checked_sha)
    assert load_approval_inventory(profile) == payload["review_digests"]
    manifest.write_text("{}", encoding="utf-8")
    with pytest.raises(train.ProfessorApprovalRequiredError, match="incohérent"):
        load_approval_inventory(profile)


def test_resume_requires_state_hashes_and_compatible_contract(tmp_path):
    cp = tmp_path / "checkpoint-1"
    with pytest.raises(ValueError, match="Checkpoint"):
        require_checkpoint(cp, "expected")
    cp.mkdir()
    with pytest.raises(ValueError, match="Checkpoint"):
        require_checkpoint(cp, "expected")
    for name in CHECKPOINT_FILES:
        (cp / name).write_text("fixture", encoding="utf-8")
    (cp / "trainer_state.json").write_text('{"global_step":1}', encoding="utf-8")
    (cp / CONTRACT_FILE).write_text(
        json.dumps(
            {
                "contract": "expected",
                "files": {name: sha256_file(cp / name) for name in CHECKPOINT_FILES},
            }
        ),
        encoding="utf-8",
    )
    assert require_checkpoint(cp, "expected") == cp
    with pytest.raises(ValueError, match="incompatible"):
        require_checkpoint(cp, "other")
    (cp / "optimizer.pt").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="incompatible"):
        require_checkpoint(cp, "expected")


def test_batch_packing_blocks_derived_question_shared_positive_and_cross_negative():
    rows = [
        {"query": "Pression exacte A ?", "docs": ["sentinelle A", "leurre A"]},
        {"query": "Pression exacte A!", "docs": ["preuve B", "leurre B"]},
        {"query": "Index du dossier C ?", "docs": ["sentinelle A", "leurre C"]},
        {"query": "Source de lecture D ?", "docs": ["preuve D", "sentinelle A"]},
        {"query": "Quel est le titre E ?", "docs": ["preuve E", "leurre E"]},
    ]
    batches = pack_batches(rows, 4, 23)
    assert batches == pack_batches(rows, 4, 23)
    assert sorted(i for batch in batches for i in batch) == list(range(5))
    batch_for_a = next(batch for batch in batches if 0 in batch)
    assert not {1, 2, 3}.intersection(batch_for_a)
    assert any(len(batch) > 1 for batch in batches)


@pytest.mark.parametrize(("batch", "accumulation", "steps"), [(2, 8, (2, 4)), (4, 8, (1, 2))])
def test_probe_benchmark_uses_equal_examples(batch, accumulation, steps):
    assert durations(batch, accumulation) == steps
    with pytest.raises(ValueError, match="dix"):
        durations(1, 1)
    report = summarize([2.0, 2.0], 64, 1000, [0.1, 0.2], 0, 0, 320)
    assert report["examples_per_second"] == 16
    assert report["tokens_per_second"] == 250
    assert report["epoch_seconds_estimate_no_eval_or_save"] == 20


def test_ranking_plan_and_provisional_metrics_do_not_label_unknown():
    row = make_row(
        "Quelle preuve figure dans la validation ?", "preuve", "leurre", split="validation"
    )
    (plan,) = validation_plan([row]).values()
    keys = list(plan["judgments"])
    unknown = ("unknown", "v1", 1, "unknown")
    metrics = known_metrics([unknown, keys[0], keys[1]], plan["judgments"])
    assert unknown not in plan["judgments"]
    assert metrics["mrr_at_10"] == 0.5 and metrics["recall_at_5"] == 1
    with pytest.raises(ValueError, match="validation"):
        validation_plan([make_row("Question hors validation ?", "preuve", "leurre")])


@pytest.mark.parametrize("accumulation", [1, 2])
def test_epoch_eval_checkpoint_and_early_stop(tmp_path, monkeypatch, accumulation):
    monkeypatch.setattr(train, "require_human_approval", lambda profile, rows: None)
    model_dir = make_fake_model(tmp_path)
    _, manifest, source, validation, heldout = make_dataset(tmp_path, n_questions=5)
    path = make_profile(
        tmp_path / "profile",
        manifest_path=manifest,
        train_path=source,
        validation_path=validation,
        test_path=heldout,
        model_dir=model_dir,
        start_training=True,
    )
    profile = train.load_profile(path)
    profile["experimental_training_profile"]["gradient_accumulation_steps"] = accumulation
    path.write_text(json.dumps(profile), encoding="utf-8")

    class FixedLossJournal(train.JsonJournalCallback):
        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            # A constant loss exercises the real early-stopping callback predictably.
            metrics["eval_loss"] = 1.0
            super().on_evaluate(args, state, control, metrics, **kwargs)

    monkeypatch.setattr(train, "JsonJournalCallback", FixedLossJournal)
    output = tmp_path / "run"
    result = train.run(
        [
            "--profile",
            str(path),
            "--output",
            str(output),
            "--early-stopping-patience",
            "1",
            "--professor-approval",
            str(path.with_name("professor-fixture.txt")),
        ]
    )
    schedule = result["schedule"]
    assert schedule["mini_batches_per_process"] == 3
    expected = 3 if accumulation == 1 else 2
    assert schedule["optimizer_steps_per_epoch"] == expected
    assert schedule["global_step"] == expected * 2
    assert schedule["eval_strategy"] == schedule["save_strategy"] == "epoch"
    from pathlib import Path

    assert Path(schedule["best_checkpoint"]).name == f"checkpoint-{expected}"
    journal = json.loads((output / "journal.json").read_text(encoding="utf-8"))
    assert [row["step"] for row in journal if row["type"] == "eval"] == [expected, 2 * expected]
