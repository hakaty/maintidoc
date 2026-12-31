import json
from pathlib import Path

import pytest
from eval.reranker import train_reranker as tr
from eval.reranker.dataset_schema import triplet_id
from transformers import AutoModelForSequenceClassification, BertConfig, BertTokenizerFast


def make_fake_model(tmp_path: Path) -> Path:
    """A tiny randomly-initialized model, saved locally -- no network access."""
    model_dir = tmp_path / "fake-model"
    model_dir.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [f"tok{i}" for i in range(200)]
    vocab_file = model_dir / "vocab.txt"
    vocab_file.write_text("\n".join(vocab), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab_file))
    tokenizer.save_pretrained(model_dir)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        num_labels=1,
    )
    AutoModelForSequenceClassification.from_config(config).save_pretrained(model_dir)
    config.save_pretrained(model_dir)
    return model_dir


def make_row(question, answer_word, negative_word, *, split="train"):
    equipment, positive_doc, negative_doc = {
        "train": ("silex70", "compressors_datasheet_silex70", "compressors_report_silex70"),
        "validation": ("brume90", "pumps_datasheet_brume90", "pumps_report_brume90"),
        "test": ("demo-reserved", "fictional-reserved-pos", "fictional-reserved-neg"),
    }[split]
    positive = (positive_doc, "v1", 1, f"p-{abs(hash((question, answer_word))) % 10**8}")
    negative = (negative_doc, "v1", 1, f"n-{abs(hash((question, negative_word))) % 10**8}")
    triplet = {
        "triplet_id": triplet_id(question, positive, negative),
        "question": question,
        "positive_text": f"Texte positif tok1 tok2 {answer_word} tok3.",
        "positive_document_id": positive[0],
        "positive_document_version": positive[1],
        "positive_page": positive[2],
        "positive_element_id": positive[3],
        "negative_text": f"Texte negatif tok4 tok5 {negative_word} tok6.",
        "negative_document_id": negative[0],
        "negative_document_version": negative[1],
        "negative_page": negative[2],
        "negative_element_id": negative[3],
        "equipment_family": "demo_family",
        "equipment_group_id": equipment,
        "category": "technical",
        "negative_type": "other_model",
        "split": split,
        "answer_anchors": [answer_word],
        "negative_rank": 1,
        "negative_reason": "Fixture de test.",
    }
    return {
        "triplet": triplet,
        "automatic": {"status": "AUTO_ACCEPTED"},
        "human": {"status": "pending", "provenance": None},
    }


def write_jsonl_records(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def make_dataset(tmp_path: Path, *, n_questions: int = 6, extra_negatives_for_first: int = 0):
    """Synthetic train/validation/test split, written as dataset_verified-style JSONL."""
    data_dir = tmp_path / "dataset"
    data_dir.mkdir()

    train_records = []
    for i in range(n_questions):
        question = f"Question d'apprentissage numero {i} ?"
        train_records.append(make_row(question, f"reponse{i}", f"leurre{i}"))
        if i == 0:
            for extra in range(extra_negatives_for_first):
                train_records.append(make_row(question, f"reponse{i}", f"autreleurre{i}_{extra}"))

    validation_records = [
        make_row(
            f"Question de validation numero {i} ?",
            f"vreponse{i}",
            f"vleurre{i}",
            split="validation",
        )
        for i in range(3)
    ]
    test_records = [
        make_row(f"Question de test numero {i} ?", f"treponse{i}", f"tleurre{i}", split="test")
        for i in range(2)
    ]

    train_path = data_dir / "train.jsonl"
    validation_path = data_dir / "validation.jsonl"
    test_path = data_dir / "test.jsonl"
    write_jsonl_records(train_path, train_records)
    write_jsonl_records(validation_path, validation_records)
    write_jsonl_records(test_path, test_records)

    from app.corpus.manifest import sha256_file

    manifest = {
        "files": {
            "train.jsonl": sha256_file(train_path),
            "validation.jsonl": sha256_file(validation_path),
            "test.jsonl": sha256_file(test_path),
        }
    }
    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return data_dir, manifest_path, train_path, validation_path, test_path


def make_profile(tmp_path: Path, *, manifest_path: Path, train_path: Path, validation_path: Path,
                  test_path: Path, model_dir: Path, start_training: bool):
    profile = {
        "model": {"id": str(model_dir), "revision": "main", "max_length": 32},
        "experimental_training_profile": {
            "precision": "fp32",
            "examples_per_device": 2,
            "gradient_accumulation_steps": 1,
            "dataloader_workers": 0,
            "device_memory_target_mib": 1024,
            "release_ollama_and_other_gpu_models_before_run": False,
        },
        "dataset": {
            "manifest": str(manifest_path),
            "train": str(train_path),
            "validation": str(validation_path),
            "test": str(test_path),
            "fields": ["triplet.question", "triplet.positive_text", "triplet.negative_text"],
            "required_automatic_status": "AUTO_ACCEPTED",
            "test_used_for_selection": False,
        },
        "authorization": {
            "honor_existing_human_gate": True,
            "alternative_annotation_protocol_requires_professor_approval": True,
            "start_training": start_training,
        },
    }
    tmp_path.mkdir(parents=True, exist_ok=True)
    from app.corpus.manifest import sha256_file

    approval = tmp_path / "professor-fixture.txt"
    approval.write_text("Synthetic unit-test fixture", encoding="utf-8")
    profile["authorization"]["professor_approval_sha256"] = sha256_file(approval)
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    return profile_path


# ---------------------------------------------------------------------------
# Refus du test, refus sans accord
# ---------------------------------------------------------------------------


def test_load_split_refuses_a_file_named_like_the_test_split(tmp_path):
    _, _, _, _, test_path = make_dataset(tmp_path)
    with pytest.raises(tr.TestSplitRefusedError):
        tr.load_split(test_path, expected_sha256="whatever")


def test_load_split_refuses_rows_whose_split_field_is_test(tmp_path):
    data_dir, _, _, _, _ = make_dataset(tmp_path)
    renamed = data_dir / "renamed.jsonl"
    renamed.write_bytes((data_dir / "test.jsonl").read_bytes())
    from app.corpus.manifest import sha256_file

    with pytest.raises(tr.TestSplitRefusedError):
        tr.load_split(renamed, expected_sha256=sha256_file(renamed))


def test_full_run_refused_without_approval_or_start_training_flag(tmp_path):
    model_dir = make_fake_model(tmp_path)
    data_dir, manifest_path, train_path, validation_path, test_path = make_dataset(tmp_path)
    profile_false = tr.load_profile(
        make_profile(
            tmp_path / "a",
            manifest_path=manifest_path,
            train_path=train_path,
            validation_path=validation_path,
            test_path=test_path,
            model_dir=model_dir,
            start_training=False,
        )
    )
    profile_true = tr.load_profile(
        make_profile(
            tmp_path / "b",
            manifest_path=manifest_path,
            train_path=train_path,
            validation_path=validation_path,
            test_path=test_path,
            model_dir=model_dir,
            start_training=True,
        )
    )
    import argparse

    no_approval = argparse.Namespace(max_steps=None, professor_approval=None)
    with pytest.raises(tr.ProfessorApprovalRequiredError):
        tr.enforce_gates(profile_true, no_approval)

    with_approval_but_flag_false = argparse.Namespace(
        max_steps=None, professor_approval="Référence : accord écrit du professeur, 2027-01-15"
    )
    with pytest.raises(tr.ProfessorApprovalRequiredError):
        tr.enforce_gates(profile_false, with_approval_but_flag_false)

    both_present = argparse.Namespace(
        max_steps=None, professor_approval=tmp_path / "b" / "professor-fixture.txt",
    )
    with pytest.raises(tr.ProfessorApprovalRequiredError, match="SQLite"):
        tr.enforce_gates(profile_true, both_present)


def test_probe_run_bypasses_gates(tmp_path):
    model_dir = make_fake_model(tmp_path)
    data_dir, manifest_path, train_path, validation_path, test_path = make_dataset(tmp_path)
    profile = tr.load_profile(
        make_profile(
            tmp_path,
            manifest_path=manifest_path,
            train_path=train_path,
            validation_path=validation_path,
            test_path=test_path,
            model_dir=model_dir,
            start_training=False,
        )
    )
    import argparse

    _, rows, validation = tr.enforce_gates(
        profile, argparse.Namespace(max_steps=10, professor_approval=None, probe=True)
    )
    assert len(rows) == 6 and validation == []


# ---------------------------------------------------------------------------
# Pas de question dominante, pas de fuite
# ---------------------------------------------------------------------------


def test_cap_negatives_per_question_bounds_a_dominant_question_deterministically(tmp_path):
    _, _, train_path, _, _ = make_dataset(tmp_path, n_questions=3, extra_negatives_for_first=10)
    rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines()]
    capped_a, report_a = tr.cap_negatives_per_question(rows, max_per_question=3, seed=42)
    capped_b, report_b = tr.cap_negatives_per_question(rows, max_per_question=3, seed=42)

    per_question = {}
    for row in capped_a:
        per_question.setdefault(row["triplet"]["question"], 0)
        per_question[row["triplet"]["question"]] += 1
    assert all(count <= 3 for count in per_question.values())
    assert report_a["dropped"] == 11 - 3  # 1 original + 10 extra = 11 for the first question
    assert [r["triplet"]["triplet_id"] for r in capped_a] == [
        r["triplet"]["triplet_id"] for r in capped_b
    ]  # reproducible given the same seed


def test_check_no_cross_split_leak_detects_shared_question(tmp_path):
    _, _, train_path, validation_path, _ = make_dataset(tmp_path)
    train_rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines()]
    validation_rows = [
        json.loads(line) for line in validation_path.read_text(encoding="utf-8").splitlines()
    ]
    tr.check_no_cross_split_leak(train_rows, validation_rows)  # no leak: does not raise

    leaking = train_rows + [validation_rows[0]]
    with pytest.raises(ValueError, match="Fuite"):
        tr.check_no_cross_split_leak(leaking, validation_rows)


# ---------------------------------------------------------------------------
# Bout en bout sur modèle factice : reproductibilité, reprise, métriques
# ---------------------------------------------------------------------------


@pytest.fixture
def tiny_profile_path(tmp_path, monkeypatch):
    # Exercise the actual Trainer on tiny data; production human gating is tested separately.
    monkeypatch.setattr(tr, "require_human_approval", lambda profile, rows: None)
    model_dir = make_fake_model(tmp_path)
    _, manifest_path, train_path, validation_path, test_path = make_dataset(
        tmp_path, n_questions=8
    )
    return make_profile(
        tmp_path / "profile_dir",
        manifest_path=manifest_path,
        train_path=train_path,
        validation_path=validation_path,
        test_path=test_path,
        model_dir=model_dir,
        start_training=True,
    )


def test_training_run_is_reproducible_with_a_fixed_seed(tmp_path, tiny_profile_path):
    def one_run(output):
        return tr.run(
            [
                "--profile",
                str(tiny_profile_path),
                "--output",
                str(output),
                "--professor-approval",
                str(tiny_profile_path.with_name("professor-fixture.txt")),
                "--max-steps",
                "12",
                "--seed",
                "4242",
                "--max-negatives-per-question",
                "8",
            ]
        )

    summary_a = one_run(tmp_path / "run_a")
    summary_b = one_run(tmp_path / "run_b")

    journal_a = json.loads((tmp_path / "run_a" / "journal.json").read_text(encoding="utf-8"))
    journal_b = json.loads((tmp_path / "run_b" / "journal.json").read_text(encoding="utf-8"))
    losses_a = [e["loss"] for e in journal_a if e["type"] == "log" and "loss" in e]
    losses_b = [e["loss"] for e in journal_b if e["type"] == "log" and "loss" in e]
    assert losses_a == losses_b
    assert summary_a["train_examples"] == summary_b["train_examples"]


def test_training_run_writes_versioned_config_and_json_journal(tmp_path, tiny_profile_path):
    output = tmp_path / "run"
    summary = tr.run(
        [
            "--profile",
            str(tiny_profile_path),
            "--output",
            str(output),
            "--professor-approval",
            str(tiny_profile_path.with_name("professor-fixture.txt")),
            "--max-steps",
            "12",
            "--seed",
            "123",
        ]
    )
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert config["schema_version"] == tr.CONFIG_SCHEMA_VERSION
    assert config["seed"] == 123
    assert config["professor_approval"]

    journal = json.loads((output / "journal.json").read_text(encoding="utf-8"))
    assert any(e["type"] == "eval" for e in journal)
    assert summary["validation_examples"] == 3
    assert (output / "model").is_dir()


def test_training_resumes_from_checkpoint_instead_of_restarting(tmp_path, tiny_profile_path):
    output = tmp_path / "run"
    tr.run(
        [
            "--profile",
            str(tiny_profile_path),
            "--output",
            str(output),
            "--professor-approval",
            str(tiny_profile_path.with_name("professor-fixture.txt")),
            "--max-steps",
            "12",
            "--seed",
            "7",
        ]
    )
    checkpoints = sorted((output / "checkpoints").glob("checkpoint-*"))
    assert checkpoints, "Aucun point de contrôle n'a été écrit."
    first_checkpoint = checkpoints[0]
    import re

    first_step = int(re.search(r"checkpoint-(\d+)", first_checkpoint.name).group(1))

    resumed_output = tmp_path / "run_resumed"
    resumed_output.mkdir()
    import shutil

    shutil.copytree(output / "checkpoints", resumed_output / "checkpoints")
    summary = tr.run(
        [
            "--profile",
            str(tiny_profile_path),
            "--output",
            str(resumed_output),
            "--professor-approval",
            str(tiny_profile_path.with_name("professor-fixture.txt")),
            "--max-steps",
            "12",
            "--seed",
            "7",
            "--resume",
            str(first_checkpoint),
        ]
    )
    assert summary is not None
    journal = json.loads((resumed_output / "journal.json").read_text(encoding="utf-8"))
    resumed_steps = [e["step"] for e in journal]
    assert min(resumed_steps) > first_step - 1
