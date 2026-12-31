"""Gated, deterministic training entry point for the MaintiDoc reranker.

Never starts a full training run on its own: `authorization.start_training`
in the profile must be `true` *and* `--professor-approval` must carry a
written reference. A bounded probe (`--max-steps` <= 10) is exempt from
both gates -- it exists only to measure GPU memory / smoke-test the code,
never to produce a model worth keeping or a score worth publishing.

The dataset loader refuses to open anything named like the test split and
re-checks every row's `split` field, so a misconfigured path can never
leak test triplets into training.
"""

import argparse
import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sentence_transformers.cross_encoder import (
    CrossEncoder,
    CrossEncoderTrainer,
    CrossEncoderTrainingArguments,
)
from sentence_transformers.cross_encoder.losses import MultipleNegativesRankingLoss
from transformers import EarlyStoppingCallback, TrainerCallback

from app.corpus.manifest import sha256_file

CONFIG_SCHEMA_VERSION = 1
FORBIDDEN_SPLIT = "test"
PROBE_STEP_LIMIT = 10


class TestSplitRefusedError(ValueError):
    pass


class ProfessorApprovalRequiredError(ValueError):
    pass


@dataclass(frozen=True)
class TrainConfig:
    schema_version: int
    profile_path: str
    model_id: str
    model_revision: str
    max_seq_length: int
    seed: int
    train_batch_size: int
    gradient_accumulation_steps: int
    fp16: bool
    num_train_epochs: float
    max_negatives_per_question: int
    early_stopping_patience: int
    output_dir: str
    is_probe: bool
    professor_approval: str | None


def load_profile(path: Path) -> dict:
    profile = json.loads(path.read_text(encoding="utf-8"))
    for key in ("model", "experimental_training_profile", "dataset", "authorization"):
        if key not in profile:
            raise ValueError(f"Profil incomplet : clé « {key} » manquante.")
    return profile


def refuse_test_split(path: Path) -> None:
    stem_parts = path.stem.lower().replace("-", "_").split("_")
    if path.name.lower() == f"{FORBIDDEN_SPLIT}.jsonl" or FORBIDDEN_SPLIT in stem_parts:
        raise TestSplitRefusedError(
            f"Lecture refusée : {path.name} ressemble à l'ensemble de test. "
            "L'entraînement ne doit jamais lire ce fichier."
        )


def load_split(path: Path, *, expected_sha256: str) -> list[dict]:
    refuse_test_split(path)
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(
            f"Empreinte inattendue pour {path.name} : attendu {expected_sha256}, obtenu {actual}."
        )
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row["triplet"]["split"] == FORBIDDEN_SPLIT:
            raise TestSplitRefusedError(
                f"Triplet de l'ensemble de test détecté dans {path.name} "
                f"({row['triplet']['triplet_id']})."
            )
    return rows


def check_no_cross_split_leak(train_rows: list[dict], validation_rows: list[dict]) -> None:
    train_ids = {r["triplet"]["triplet_id"] for r in train_rows}
    validation_ids = {r["triplet"]["triplet_id"] for r in validation_rows}
    overlap = train_ids & validation_ids
    if overlap:
        raise ValueError(
            f"Fuite détectée : {len(overlap)} triplets présents dans les deux ensembles."
        )
    train_questions = {r["triplet"]["question"] for r in train_rows}
    validation_questions = {r["triplet"]["question"] for r in validation_rows}
    question_overlap = train_questions & validation_questions
    if question_overlap:
        raise ValueError(
            f"Fuite détectée : {len(question_overlap)} questions présentes dans "
            "l'apprentissage et la validation."
        )


def cap_negatives_per_question(
    rows: list[dict], *, max_per_question: int, seed: int
) -> tuple[list[dict], dict]:
    """Deterministically subsample so a question with many negatives can't dominate training."""
    by_question: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_question[row["triplet"]["question"]].append(row)
    rng = random.Random(seed)
    kept = []
    dropped = 0
    for group in by_question.values():
        ordered = sorted(group, key=lambda r: r["triplet"]["triplet_id"])
        if len(ordered) > max_per_question:
            rng.shuffle(ordered)
            kept.extend(ordered[:max_per_question])
            dropped += len(ordered) - max_per_question
        else:
            kept.extend(ordered)
    kept.sort(key=lambda r: r["triplet"]["triplet_id"])
    return kept, {"questions": len(by_question), "kept": len(kept), "dropped": dropped}


def to_dataset(rows: list[dict]) -> Dataset:
    return Dataset.from_dict(
        {
            "question": [r["triplet"]["question"] for r in rows],
            "positive": [r["triplet"]["positive_text"] for r in rows],
            "negative": [r["triplet"]["negative_text"] for r in rows],
        }
    )


class JsonJournalCallback(TrainerCallback):
    """Writes every log/eval event to a JSON file as training progresses."""

    def __init__(self, path: Path):
        self.path = path
        self.events: list[dict] = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            self.events.append({"step": state.global_step, "type": "log", **logs})
            self._flush()

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics:
            self.events.append({"step": state.global_step, "type": "eval", **metrics})
            self._flush()

    def _flush(self) -> None:
        self.path.write_text(
            json.dumps(self.events, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Entraînement gardé du reranker MaintiDoc.")
    parser.add_argument(
        "--profile", type=Path, default=Path("eval/reranker/auto_experiment_profile.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--professor-approval",
        type=str,
        default=None,
        help=(
            "Référence écrite de l'accord du professeur "
            "(obligatoire pour un entraînement complet)."
        ),
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=(
            f"Limite de pas. Une valeur <= {PROBE_STEP_LIMIT} est un essai jetable qui "
            "ne nécessite ni accord ni authorization.start_training."
        ),
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--max-negatives-per-question", type=int, default=8)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261231)
    return parser


def is_probe_run(max_steps: int | None) -> bool:
    return max_steps is not None and max_steps <= PROBE_STEP_LIMIT


def enforce_gates(profile: dict, args: argparse.Namespace) -> None:
    if is_probe_run(args.max_steps):
        return
    if not profile["authorization"].get("start_training"):
        raise ProfessorApprovalRequiredError(
            "Entraînement complet refusé : authorization.start_training est faux dans le profil."
        )
    if not args.professor_approval:
        raise ProfessorApprovalRequiredError(
            "Entraînement complet refusé : fournir --professor-approval avec une référence écrite."
        )


def build_config(profile: dict, args: argparse.Namespace) -> TrainConfig:
    model = profile["model"]
    training = profile["experimental_training_profile"]
    return TrainConfig(
        schema_version=CONFIG_SCHEMA_VERSION,
        profile_path=str(args.profile),
        model_id=model["id"],
        model_revision=model["revision"],
        max_seq_length=model["max_length"],
        seed=args.seed,
        train_batch_size=training["examples_per_device"],
        gradient_accumulation_steps=training["gradient_accumulation_steps"],
        fp16=training["precision"] == "fp16",
        num_train_epochs=1.0 if is_probe_run(args.max_steps) else 3.0,
        max_negatives_per_question=args.max_negatives_per_question,
        early_stopping_patience=args.early_stopping_patience,
        output_dir=str(args.output),
        is_probe=is_probe_run(args.max_steps),
        professor_approval=args.professor_approval,
    )


def load_train_and_validation(profile: dict, *, max_negatives_per_question: int, seed: int):
    dataset = profile["dataset"]
    manifest = json.loads(Path(dataset["manifest"]).read_text(encoding="utf-8"))
    train_rows = load_split(
        Path(dataset["train"]), expected_sha256=manifest["files"]["train.jsonl"]
    )
    validation_rows = load_split(
        Path(dataset["validation"]), expected_sha256=manifest["files"]["validation.jsonl"]
    )
    check_no_cross_split_leak(train_rows, validation_rows)
    train_rows, train_cap_report = cap_negatives_per_question(
        train_rows, max_per_question=max_negatives_per_question, seed=seed
    )
    return train_rows, validation_rows, train_cap_report


def run(argv=None) -> dict:
    args = build_parser().parse_args(argv)
    profile = load_profile(args.profile)
    enforce_gates(profile, args)
    set_all_seeds(args.seed)

    config = build_config(profile, args)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    train_rows, validation_rows, cap_report = load_train_and_validation(
        profile, max_negatives_per_question=args.max_negatives_per_question, seed=args.seed
    )
    train_dataset = to_dataset(train_rows)
    validation_dataset = to_dataset(validation_rows)

    model = CrossEncoder(
        config.model_id,
        revision=config.model_revision,
        cache_folder="models",
        max_length=config.max_seq_length,
    )
    loss = MultipleNegativesRankingLoss(model)
    steps_per_epoch = max(1, len(train_dataset) // config.train_batch_size)

    training_args = CrossEncoderTrainingArguments(
        output_dir=str(args.output / "checkpoints"),
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        fp16=config.fp16 and torch.cuda.is_available(),
        seed=config.seed,
        max_steps=args.max_steps if args.max_steps is not None else -1,
        eval_strategy="steps" if not config.is_probe else "no",
        eval_steps=steps_per_epoch if not config.is_probe else None,
        save_strategy="steps" if not config.is_probe else "no",
        save_steps=steps_per_epoch if not config.is_probe else None,
        load_best_model_at_end=not config.is_probe,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataloader_num_workers=0,
        report_to=[],
    )

    callbacks = [JsonJournalCallback(args.output / "journal.json")]
    if not config.is_probe:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=config.early_stopping_patience))

    trainer = CrossEncoderTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset if not config.is_probe else None,
        loss=loss,
        callbacks=callbacks,
    )

    resume_from = str(args.resume) if args.resume and args.resume.exists() else None
    trainer.train(resume_from_checkpoint=resume_from)

    if not config.is_probe:
        model.save_pretrained(str(args.output / "model"))

    summary = {
        "config": asdict(config),
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "negative_cap_report": cap_report,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    run()
