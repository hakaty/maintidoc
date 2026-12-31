"""Train the reranker only after validating the dataset and written approvals."""

import argparse
import json
import math
import random
import re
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
from sentence_transformers.cross_encoder.losses import RankNetLoss
from transformers import EarlyStoppingCallback, TrainerCallback

from app.corpus.manifest import sha256_file
from eval.reranker.training_batches import ConflictFreeSampler
from eval.reranker.training_safety import (
    PROBE_STEP_LIMIT,
    ResumeContractCallback,
    TestSplitRefusedError,
    build_resume_contract,
    enforce_mode,
    is_probe_run,
    ownership,
    refuse_test_split,
    require_checkpoint,
    require_human_approval,
    verify_frozen_boundaries,
)
from eval.reranker.training_safety import (
    ProfessorApprovalRequiredError as ProfessorApprovalRequiredError,
)

CONFIG_SCHEMA_VERSION = 2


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


def load_split(
    path: Path,
    *,
    expected_sha256: str,
    expected_split: str | None = None,
    reserved: Path | None = None,
) -> list[dict]:
    refuse_test_split(path, reserved)
    if not path.is_file() or sha256_file(path) != expected_sha256:
        raise ValueError(f"Empreinte incoherente pour {path.name}.")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise ValueError(f"Ensemble vide : {path.name}.")
    for row in rows:
        split = row["triplet"]["split"]
        if split == "test":
            raise TestSplitRefusedError(f"Triplet de test detecte dans {path.name}.")
        if split not in {"train", "validation"} or (expected_split and split != expected_split):
            raise ValueError(f"Ensemble inattendu dans {path.name}.")
    return rows


def check_no_cross_split_leak(train_rows: list[dict], validation_rows: list[dict]) -> None:
    train, validation = ownership(train_rows), ownership(validation_rows)
    if any(train[key] & validation[key] for key in train):
        raise ValueError("Fuite detectee entre train et validation : provenance partagee.")


def read_manifest(profile: dict) -> dict:
    dataset = profile["dataset"]
    path = Path(dataset["manifest"])
    reserved = Path(dataset["test"]) if dataset.get("test") else None
    refuse_test_split(path, reserved)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        for split in ("train", "validation"):
            if not re.fullmatch("[0-9a-f]{64}", manifest["files"][f"{split}.jsonl"]):
                raise ValueError("Empreinte du manifeste invalide.")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError("Manifeste du dataset absent ou incoherent.") from error
    if dataset.get("test_used_for_selection") is not False:
        raise ValueError("Le profil doit exclure le test de toute selection.")
    return manifest


def load_allowed_split(profile: dict, manifest: dict, split: str) -> list[dict]:
    if split not in {"train", "validation"}:
        raise TestSplitRefusedError("Seuls train et validation peuvent etre lus.")
    dataset = profile["dataset"]
    return load_split(
        Path(dataset[split]),
        expected_sha256=manifest["files"][f"{split}.jsonl"],
        expected_split=split,
        reserved=Path(dataset["test"]) if dataset.get("test") else None,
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
    triplets = [record["triplet"] for record in rows]
    return Dataset.from_dict(
        {
            "query": [row["question"] for row in triplets],
            "docs": [[row["positive_text"], row["negative_text"]] for row in triplets],
            "labels": [[1.0, 0.0] for _ in triplets],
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
            "Référence écrite de l'accord du professeur (obligatoire pour un entraînement complet)."
        ),
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=(f"Pas d optimiseur. Avec --probe, choisir de 1 a {PROBE_STEP_LIMIT}."),
    )
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--max-negatives-per-question", type=int, default=8)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261231)
    return parser


def enforce_gates(profile: dict, args: argparse.Namespace):
    probe = enforce_mode(profile, args)
    manifest = read_manifest(profile)
    train = load_allowed_split(profile, manifest, "train")
    validation = [] if probe else load_allowed_split(profile, manifest, "validation")
    verify_frozen_boundaries(train + validation)
    if not probe:
        check_no_cross_split_leak(train, validation)
        require_human_approval(profile, train + validation)
    return manifest, train, validation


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


def trainer_arguments(config: TrainConfig, max_steps: int | None):
    strategy = "no" if config.is_probe else "epoch"
    return CrossEncoderTrainingArguments(
        output_dir=str(Path(config.output_dir) / "checkpoints"),
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        fp16=config.fp16 and torch.cuda.is_available(),
        seed=config.seed,
        max_steps=max_steps if max_steps is not None else -1,
        eval_strategy=strategy,
        save_strategy=strategy,
        load_best_model_at_end=not config.is_probe,
        metric_for_best_model="eval_loss" if not config.is_probe else None,
        greater_is_better=False if not config.is_probe else None,
        restore_callback_states_from_checkpoint=not config.is_probe,
        dataloader_num_workers=0,
        batch_sampler=ConflictFreeSampler,
        logging_steps=1,
        report_to=[],
    )


def run(argv=None) -> dict:
    args = build_parser().parse_args(argv)
    profile = load_profile(args.profile)
    manifest, train_rows, validation_rows = enforce_gates(profile, args)
    config = build_config(profile, args)
    contract = build_resume_contract(config, manifest, args)
    resume_from = (
        require_checkpoint(
            args.resume,
            contract,
            fp16=config.fp16 and torch.cuda.is_available(),
        )
        if args.resume is not None
        else None
    )
    if config.is_probe and not args.output.resolve().is_relative_to(
        Path("exports/e33-corrections/probes").resolve()
    ):
        raise ValueError(
            "Un probe exige un dossier de sortie isole sous exports/e33-corrections/probes."
        )
    args.output.mkdir(parents=True, exist_ok=not config.is_probe)
    set_all_seeds(args.seed)
    train_rows, cap_report = cap_negatives_per_question(
        train_rows,
        max_per_question=args.max_negatives_per_question,
        seed=args.seed,
    )
    (args.output / "config.json").write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    model = CrossEncoder(
        config.model_id,
        revision=config.model_revision,
        cache_folder="models",
        max_length=config.max_seq_length,
        local_files_only=True,
    )
    training_args = trainer_arguments(config, args.max_steps)
    callbacks = [JsonJournalCallback(args.output / "journal.json")]
    if not config.is_probe:
        callbacks.extend(
            [
                EarlyStoppingCallback(early_stopping_patience=config.early_stopping_patience),
                ResumeContractCallback(contract),
            ]
        )
    trainer = CrossEncoderTrainer(
        model=model,
        args=training_args,
        train_dataset=to_dataset(train_rows),
        eval_dataset=to_dataset(validation_rows) if not config.is_probe else None,
        loss=RankNetLoss(model, reduction_log="natural"),
        callbacks=callbacks,
    )
    mini_batches = len(trainer.get_train_dataloader())
    trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    if not config.is_probe:
        model.save_pretrained(str(args.output / "model"))
    summary = {
        "config": asdict(config),
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "negative_cap_report": cap_report,
        "schedule": {
            "mini_batches_per_process": mini_batches,
            "optimizer_steps_per_epoch": math.ceil(
                mini_batches / config.gradient_accumulation_steps
            ),
            "eval_strategy": str(training_args.eval_strategy.value),
            "save_strategy": str(training_args.save_strategy.value),
            "metric_for_best_model": training_args.metric_for_best_model,
            "greater_is_better": training_args.greater_is_better,
            "load_best_model_at_end": training_args.load_best_model_at_end,
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "global_step": trainer.state.global_step,
        },
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    run()
