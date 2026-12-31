"""Bounded run policies, exact human approvals and checkpoint compatibility."""

import json
import os
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

from transformers import TrainerCallback

from app.corpus.manifest import sha256_file
from eval.reranker.balance_dataset import CATALOG as EXTENSION
from eval.reranker.balance_dataset import read_extension
from eval.reranker.dataset_schema import Triplet, fingerprint, words

PROBE_STEP_LIMIT = 10
MIN_HUMAN_ACCEPTANCES = 800
CHECKPOINT_FILES = (
    "config.json",
    "model.safetensors",
    "trainer_state.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
)
CONTRACT_FILE = "maintidoc_resume.json"
PARTITION_PATH = Path("eval/reranker/balance_manifest_v1.json")
CORPUS_CATALOG = Path("data/corpus/content.json")


class TestSplitRefusedError(ValueError):
    pass


class ProfessorApprovalRequiredError(ValueError):
    pass


def refuse_test_split(path: Path, reserved: Path | None = None) -> None:
    for candidate in (path, path.resolve()):
        if "test" in re.split(r"[-_]", candidate.stem.lower()):
            raise TestSplitRefusedError(f"Lecture refusée pour l’ensemble de test : {path.name}.")
    if reserved is not None and reserved.exists() and path.exists() and path.samefile(reserved):
        raise TestSplitRefusedError(f"Lecture refusée pour un alias du test : {path.name}.")


def is_probe_run(max_steps: int | None) -> bool:
    return type(max_steps) is int and 1 <= max_steps <= PROBE_STEP_LIMIT


def enforce_mode(profile: dict, args) -> bool:
    steps = args.max_steps
    if steps is not None and (type(steps) is not int or steps < 1):
        raise ValueError("max_steps doit être un entier strictement positif.")
    if getattr(args, "probe", False):
        if not is_probe_run(steps):
            raise ValueError("Un probe explicite exige de 1 à 10 pas d’optimiseur.")
        if getattr(args, "resume", None) is not None:
            raise ValueError("Un probe ne peut reprendre aucun checkpoint.")
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise ValueError("Un probe doit utiliser un seul processus.")
        return True
    if is_probe_run(steps):
        raise ValueError("Un essai de 1 à 10 pas exige l’option explicite --probe.")
    authorization = profile["authorization"]
    if authorization.get("start_training") is not True:
        raise ProfessorApprovalRequiredError(
            "Entraînement complet refusé : start_training est faux."
        )
    if authorization.get("honor_existing_human_gate") is not True:
        raise ProfessorApprovalRequiredError("Le contrôle humain doit rester actif.")
    if not args.professor_approval:
        raise ProfessorApprovalRequiredError("Accord écrit du professeur requis.")
    path = Path(args.professor_approval)
    reserved = profile["dataset"].get("test")
    refuse_test_split(path, Path(reserved) if reserved else None)
    if (
        path.suffix.lower() not in {".txt", ".md", ".pdf"}
        or not path.is_file()
        or path.stat().st_size == 0
        or sha256_file(path) != authorization.get("professor_approval_sha256")
    ):
        raise ProfessorApprovalRequiredError("Accord écrit absent ou empreinte non épinglée.")
    return False


def require_human_approval(profile: dict, records: list[dict]) -> None:
    rows = [Triplet.model_validate(record["triplet"]) for record in records]
    digests = {row.triplet_id: row.review_digest for row in rows}
    if len(digests) != len(rows):
        raise ValueError("Identifiants dupliqués dans le lot soumis au contrôle humain.")
    held_out = load_approval_inventory(profile)
    if set(held_out) & digests.keys():
        raise ValueError("Inventaire de revue incompatible avec la séparation documentaire.")
    digests.update(held_out)
    journals = profile["authorization"].get("review_journals", [])
    if not isinstance(journals, list) or not journals:
        raise ProfessorApprovalRequiredError("Journaux SQLite de revue humaine requis.")
    statuses = defaultdict(set)
    for value in journals:
        path = Path(value)
        reserved = profile["dataset"].get("test")
        refuse_test_split(path, Path(reserved) if reserved else None)
        if path.suffix != ".sqlite3" or not path.is_file():
            raise ProfessorApprovalRequiredError("Journal SQLite de revue humaine inaccessible.")
        for identifier, decision in read_authorized_decisions(path, digests):
            statuses[identifier].add(decision)
    accepted = sum(decisions == {"accepted"} for decisions in statuses.values())
    if accepted < MIN_HUMAN_ACCEPTANCES:
        raise ProfessorApprovalRequiredError(
            f"{accepted} acceptations humaines distinctes sur les {MIN_HUMAN_ACCEPTANCES} requises."
        )
    if accepted != len(digests):
        raise ProfessorApprovalRequiredError("Chaque triplet utilisé doit avoir été accepté.")


def read_authorized_decisions(path: Path, digests: dict[str, str]) -> list[tuple[str, str]]:
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        return connection.execute(
            """
            SELECT d.triplet_id, d.decision
            FROM decisions AS d
            JOIN json_each(?) AS scope ON scope.key = d.triplet_id AND scope.value = d.digest
            WHERE d.sequence = (SELECT max(latest.sequence) FROM decisions AS latest
                WHERE latest.triplet_id = d.triplet_id AND latest.digest = d.digest)
        """,
            (json.dumps(digests),),
        ).fetchall()


def load_approval_inventory(profile: dict) -> dict[str, str]:
    """A separately authorized, content-free witness can contribute held-out approvals."""
    specification = profile["authorization"].get("review_inventory")
    if specification is None:
        return {}
    try:
        reserved = Path(profile["dataset"]["test"])
        path = Path(specification["path"])
        manifest_path = Path(profile["dataset"]["manifest"])
        refuse_test_split(path, reserved)
        refuse_test_split(manifest_path, reserved)
        if path.suffix != ".json" or sha256_file(path) != specification["sha256"]:
            raise ValueError("Empreinte d’inventaire incorrecte.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        inventory = json.loads(path.read_text(encoding="utf-8"))
        if set(inventory) != {"manifest_sha256", "test_sha256", "review_digests"} or (
            inventory["manifest_sha256"] != sha256_file(manifest_path)
            or inventory["test_sha256"] != manifest["files"]["test.jsonl"]
        ):
            raise ValueError("Inventaire incompatible avec le manifeste.")
        digests = inventory["review_digests"]
        if not digests or not all(
            re.fullmatch(r"e32-[0-9a-f]{24}", key) and re.fullmatch(r"[0-9a-f]{64}", digest)
            for key, digest in digests.items()
        ):
            raise ValueError("Inventaire de revue mal formé.")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ProfessorApprovalRequiredError("Inventaire de revue absent ou incohérent.") from error
    return digests


def ownership(records: list[dict]) -> dict:
    result = defaultdict(set)
    for record in records:
        triplet = record["triplet"]
        result["id"].add(triplet["triplet_id"])
        result["question"].add(words(triplet["question"]))
        result["equipment"].add(triplet["equipment_group_id"])
        for side in ("positive", "negative"):
            result["document"].add(triplet[f"{side}_document_id"])
            result["passage"].add(words(triplet[f"{side}_text"]))
    return result


def verify_frozen_boundaries(records: list[dict]) -> None:
    partition = json.loads(PARTITION_PATH.read_text(encoding="utf-8"))["partition"]
    base = json.loads(CORPUS_CATALOG.read_text(encoding="utf-8"))
    editions = {
        (item["document_id"], item["document_version"]): item["equipment_id"] for item in base
    } | {(item["id"], "v1"): item["equipment"] for item in read_extension(EXTENSION)}
    for record in records:
        row = Triplet.model_validate(record["triplet"])
        positive = editions.get(row.positive_key[:2])
        negative = editions.get(row.negative_key[:2])
        if (
            row.split not in {"train", "validation"}
            or positive != row.equipment_group_id
            or partition.get(positive) != row.split
            or partition.get(negative) != row.split
        ):
            raise ValueError("Fuite : édition ou équipement hors partition documentaire gelée.")


def build_resume_contract(config, manifest, args) -> str:
    source = Path(config.model_id)
    local_model = {
        name: sha256_file(source / name)
        for name in ("config.json", "model.safetensors", "tokenizer.json")
        if (source / name).is_file()
    }
    return fingerprint(
        [
            config.model_id,
            config.model_revision,
            config.max_seq_length,
            config.seed,
            config.train_batch_size,
            config.gradient_accumulation_steps,
            config.fp16,
            config.num_train_epochs,
            config.max_negatives_per_question,
            config.early_stopping_patience,
            args.max_steps,
            int(os.environ.get("WORLD_SIZE", "1")),
            manifest["files"]["train.jsonl"],
            manifest["files"]["validation.jsonl"],
            local_model,
            [version(package) for package in ("torch", "transformers", "sentence-transformers")],
            "ranknet-conflict-free-epoch-v1",
        ]
    )


def checkpoint_files(world_size: int, fp16: bool) -> tuple[str, ...]:
    files = (
        CHECKPOINT_FILES
        if world_size == 1
        else (
            CHECKPOINT_FILES[:-1] + tuple(f"rng_state_{index}.pth" for index in range(world_size))
        )
    )
    return files + (("scaler.pt",) if fp16 else ())


def require_checkpoint(path: Path, contract: str, *, fp16: bool = False) -> Path:
    path = path.resolve(strict=True) if path.exists() else path
    match = re.fullmatch(r"checkpoint-([1-9]\d*)", path.name)
    required = checkpoint_files(int(os.environ.get("WORLD_SIZE", "1")), fp16)
    if not match or not path.is_dir() or not (path / CONTRACT_FILE).is_file():
        raise ValueError("Checkpoint absent ou compatible uniquement avec le protocole MaintiDoc.")
    try:
        metadata = json.loads((path / CONTRACT_FILE).read_text(encoding="utf-8"))
        state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
        valid = (
            metadata["contract"] == contract
            and type(state["global_step"]) is int
            and state["global_step"] == int(match[1])
            and all(
                (artifact := path / name).is_file()
                and artifact.stat().st_size
                and sha256_file(artifact) == metadata["files"][name]
                for name in required
            )
        )
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise ValueError("Checkpoint incomplet ou illisible.") from error
    if not valid:
        raise ValueError("Checkpoint incomplet ou incompatible avec le modèle et le lot.")
    return path


class ResumeContractCallback(TrainerCallback):
    def __init__(self, contract: str):
        self.contract = contract

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            filenames = checkpoint_files(args.world_size, args.fp16)
            files = {
                name: sha256_file(path / name) for name in filenames if (path / name).is_file()
            }
            (path / CONTRACT_FILE).write_text(
                json.dumps({"contract": self.contract, "files": files}),
                encoding="utf-8",
            )
