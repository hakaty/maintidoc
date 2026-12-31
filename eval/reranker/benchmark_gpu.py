"""Fresh-process, bounded CUDA timing for the pinned reranker (no weight export)."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from sentence_transformers.cross_encoder import CrossEncoder
from sentence_transformers.cross_encoder.losses import RankNetLoss

from eval.reranker.auto_exports import dump
from eval.reranker.dataset_schema import fingerprint
from eval.reranker.train_reranker import (
    cap_negatives_per_question,
    load_allowed_split,
    load_profile,
    read_manifest,
    set_all_seeds,
    to_dataset,
)
from eval.reranker.training_batches import pack_batches
from eval.reranker.training_safety import enforce_mode, verify_frozen_boundaries

CONFIGURATIONS = {"A": (2, 8), "B": (4, 4), "C": (8, 2), "D": (4, 8)}
WARM_EXAMPLES = 32
MEASURE_EXAMPLES = 64
SEED = 20261231
OUTPUT_ROOT = Path("exports/e33-corrections/probes")


def durations(batch, accumulation, warm_examples=WARM_EXAMPLES, measure_examples=MEASURE_EXAMPLES):
    step = batch * accumulation
    if step < 1 or warm_examples < step or measure_examples < step:
        raise ValueError("Dimensions de probe incorrectes.")
    if warm_examples % step or measure_examples % step:
        raise ValueError("Chaque phase doit couvrir des pas entiers.")
    warm = warm_examples // step
    measure = measure_examples // step
    if warm + measure > 10:
        raise ValueError("Le probe dépasse dix pas d’optimiseur, échauffement compris.")
    return warm, measure


def summarize(timings, examples, tokens, mini_batches, allocated, reserved, train_size):
    total = sum(timings)
    return {
        "optimizer_steps": len(timings),
        "examples": examples,
        "tokens": tokens,
        "seconds": total,
        "seconds_per_optimizer_step": mean(timings),
        "seconds_per_mini_batch": mean(mini_batches),
        "examples_per_second": examples / total,
        "tokens_per_second": tokens / total,
        "peak_allocated_mib": allocated / 2**20,
        "peak_reserved_mib": reserved / 2**20,
        "epoch_seconds_estimate_no_eval_or_save": train_size * total / examples,
    }


def phase(examples, model, loss, optimizer, scaler, batch, accumulation, train_size):
    step_examples = batch * accumulation
    inputs = [(row["query"], document) for row in examples for document in row["docs"]]
    # Count non-padding tokens outside the timed interval.
    tokens = sum(
        int(model.preprocess(inputs[i : i + 2 * batch])["attention_mask"].sum().item())
        for i in range(0, len(inputs), 2 * batch)
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    steps_ms = []
    batches_ms = []
    skipped = 0
    for start in range(0, len(examples), step_examples):
        torch.cuda.synchronize()
        begin = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for offset in range(start, start + step_examples, batch):
            started = perf_counter()
            chunk = examples[offset : offset + batch]
            features = [[row["query"] for row in chunk], [row["docs"] for row in chunk]]
            labels = [torch.tensor(row["labels"], device="cuda") for row in chunk]
            with torch.autocast("cuda", dtype=torch.float16):
                value = loss(features, labels) / accumulation
            scaler.scale(value).backward()
            torch.cuda.synchronize()
            batches_ms.append(perf_counter() - started)
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        skipped += int(scaler.get_scale() < scale)
        steps_ms.append(perf_counter() - begin)
    report = summarize(
        steps_ms,
        len(examples),
        tokens,
        batches_ms,
        torch.cuda.max_memory_allocated(),
        torch.cuda.max_memory_reserved(),
        train_size,
    )
    report["optimizer_steps_applied"] = len(steps_ms) - skipped
    report["optimizer_steps_skipped_overflow"] = skipped
    return report


def main():
    parser = argparse.ArgumentParser(description="Probe CUDA jetable, sans sauvegarde de modèle.")
    parser.add_argument("--probe", action="store_true", required=True)
    parser.add_argument("--configuration", choices=CONFIGURATIONS, required=True)
    parser.add_argument(
        "--profile", type=Path, default=Path("eval/reranker/auto_experiment_profile.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    batch, accumulation = CONFIGURATIONS[args.configuration]
    warm, measured = durations(batch, accumulation)
    profile = load_profile(args.profile)
    args.max_steps = warm + measured
    enforce_mode(profile, args)
    if not args.output.resolve().is_relative_to(OUTPUT_ROOT.resolve()):
        raise ValueError("Le probe exige un nouveau dossier sous exports/e33-corrections/probes.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible.")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = read_manifest(profile)
    records = load_allowed_split(profile, manifest, "train")
    verify_frozen_boundaries(records)
    records, _ = cap_negatives_per_question(records, max_per_question=8, seed=SEED)
    dataset = to_dataset(records)
    packs = pack_batches(dataset, 8, SEED)
    indices = [i for pack in packs if len(pack) == 8 for i in pack][
        : WARM_EXAMPLES + MEASURE_EXAMPLES
    ]
    if len(indices) != WARM_EXAMPLES + MEASURE_EXAMPLES:
        raise ValueError("Le train autorisé ne contient pas assez de mini-lots comparables.")
    examples = [dataset[i] for i in indices]
    spec = profile["model"]
    report = {
        "configuration": args.configuration,
        "batch": batch,
        "accumulation": accumulation,
        "model": spec,
        "seed": SEED,
        "training_sha256": manifest["files"]["train.jsonl"],
        "same_examples_sha256": fingerprint([records[i]["triplet"]["triplet_id"] for i in indices]),
        "host_pid": os.getpid(),
        "device": torch.cuda.get_device_name(),
        "steps_planned_total": warm + measured,
    }
    set_all_seeds(SEED)
    try:
        model = CrossEncoder(
            spec["id"],
            revision=spec["revision"],
            cache_folder="models",
            device="cuda",
            max_length=spec["max_length"],
            local_files_only=True,
        )
        model.train()
        loss = RankNetLoss(model, reduction_log="natural")
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
        scaler = torch.amp.GradScaler("cuda")
        report["warmup"] = phase(
            examples[:WARM_EXAMPLES],
            model,
            loss,
            optimizer,
            scaler,
            batch,
            accumulation,
            len(records),
        )
        report["measurement"] = phase(
            examples[WARM_EXAMPLES:],
            model,
            loss,
            optimizer,
            scaler,
            batch,
            accumulation,
            len(records),
        )
        report["status"] = "success"
    except torch.cuda.OutOfMemoryError:
        report["status"] = "oom"
    dump(args.output / "timings.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
