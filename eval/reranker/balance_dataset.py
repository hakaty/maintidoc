"""Prepare an isolated E3.2 extension and a balanced, auditable review lot."""

import argparse
import json
import random
from collections import Counter, defaultdict, deque
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas
from scripts.generate_corpus import HEIGHT, WIDTH, paragraph

from app.corpus.backup import restore_corpus
from app.corpus.ingest import ingest
from app.corpus.manifest import (
    DocumentSpec,
    Manifest,
    load_manifest,
    resolve_under,
    save_manifest,
    sha256_file,
)
from app.indexing.embedder import unload_query_embedder
from eval.reranker.build_dataset import QUESTIONS, SEED, Seed, make_triplets, read_seeds
from eval.reranker.dataset_schema import Triplet, read_jsonl, write_jsonl
from eval.reranker.validate_dataset import (
    frozen_partition,
    index_arguments,
    load_corpus,
    open_index,
    validate,
)
from eval.run_corpus_ranking import MANIFEST, text_sha256

CATALOG = Path(__file__).with_name("extension_v1.txt")
INITIAL_SHA = "3eb89dd8f2a8e59404f3db5204513d5d272220e257a9be2005ff14b42bad02ca"


def read_extension(path: Path) -> list[dict]:
    documents = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("@ "):
            equipment, family, split, doc_id, kind, title = line[2:].split("|")
            documents.append(
                {
                    "equipment": equipment,
                    "family": family,
                    "split": split,
                    "id": doc_id,
                    "kind": kind,
                    "title": title,
                    "facts": [],
                }
            )
        else:
            documents[-1]["facts"].append(line.split("|"))
    return documents


def render_extension(documents: list[dict], root: Path):
    original = load_manifest(MANIFEST).documents
    original_ids = {doc.document_id for doc in original}
    partition = frozen_partition()
    extra = {}
    specs = []
    seeds = []
    if not 30 <= len(original) + len(documents) <= 50:
        raise ValueError("Le corpus combiné doit contenir entre 30 et 50 éditions.")
    root.mkdir()
    for entry in documents:
        equipment = entry["equipment"]
        split = entry["split"]
        if equipment in partition or split not in {"train", "validation"}:
            raise ValueError("Équipement ajouté en dehors de la réserve autorisée.")
        if extra.setdefault(equipment, split) != split or entry["id"] in original_ids:
            raise ValueError("Référence documentaire dupliquée ou groupe partagé.")
        original_ids.add(entry["id"])
        relative = f"{entry['id']}.pdf"
        path = resolve_under(root, relative)
        canvas = Canvas(str(path), pagesize=(WIDTH, HEIGHT), invariant=1, pageCompression=1)
        canvas.setTitle(entry["title"])
        canvas.setAuthor("MaintiDoc — corpus de simulation")
        canvas.setFillColor(HexColor("#15395b"))
        paragraph(canvas, "MAINTIDOC · FICHE DE SIMULATION", 44, 791, 507, 11)
        top = paragraph(canvas, entry["title"], 44, 740, 507, 23) - 32
        for category, anchor, question, fact in entry["facts"]:
            top = paragraph(canvas, fact, 44, top, 507, 14) - 25
            seeds.append(Seed(entry["id"], "v1", 1, category, "text", [anchor], question))
        footer = "Données fictives. Usage pédagogique hors matériel réel."
        paragraph(canvas, footer, 44, 74, 507, 10)
        canvas.save()
        specs.append(
            DocumentSpec(
                document_id=entry["id"],
                document_version="v1",
                title=entry["title"],
                equipment_type=entry["family"],
                equipment_id=equipment,
                document_type=entry["kind"],
                access_groups=["e32_review"],
                source_file=relative,
                sha256=sha256_file(path),
                provenance="MaintiDoc, scénarios documentaires synthétiques originaux E3.2-FIX",
                synthetic=True,
            )
        )
    return Manifest(documents=specs), Manifest(documents=original + specs), extra, seeds


def stratified_lot(rows: list[Triplet], size: int, seed: int) -> list[Triplet]:
    """Cycle equipment and questions before taking additional pairs for a question."""
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row.equipment_group_id][row.question].append(row)
    rng = random.Random(seed)
    equipment_queues = []
    for equipment in sorted(grouped):
        question_queues = []
        for question in sorted(grouped[equipment]):
            candidates = sorted(grouped[equipment][question], key=lambda row: row.triplet_id)
            rng.shuffle(candidates)
            question_queues.append(deque(candidates))
        rng.shuffle(question_queues)
        equipment_queues.append(deque(question_queues))
    active = deque(equipment_queues)
    selected = []
    while active and len(selected) < size:
        questions = active.popleft()
        candidates = questions.popleft()
        selected.append(candidates.popleft())
        if candidates:
            questions.append(candidates)
        if questions:
            active.append(questions)
    return selected


def select_lot(rows: list[Triplet], bank: list[Triplet], seed: int) -> list[Triplet]:
    train = [row for row in rows if row.split == "train"]
    validation = [row for row in rows if row.split == "validation"]
    test = [row for row in bank if row.split == "test"]
    # Retain the training reserve up to the 1,500-example ceiling at the target ratio.
    train = stratified_lot(train, 1050, seed)
    holdout_size = round(len(train) * 3 / 14)
    return (
        train
        + stratified_lot(validation, holdout_size, seed + 1)
        + stratified_lot(test, holdout_size, seed + 2)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Constituer un lot de revue E3.2 équilibré.")
    index_arguments(parser)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha256_file(args.initial) != INITIAL_SHA:
        parser.error("Le fichier initial doit correspondre au lot E3.2 publié.")
    if args.output.exists() or args.root.exists():
        parser.error("Utiliser des répertoires nouveaux pour l’index et les résultats.")
    bank = read_jsonl(args.initial)
    args.output.mkdir(parents=True)
    sources = args.output / "sources"
    extension, combined, extra, seeds = render_extension(read_extension(CATALOG), sources)
    manifest = args.output / "corpus.json"
    save_manifest(manifest, combined)
    index = open_index(args.schema, args.root)
    restored = restore_corpus(index, args.archive)
    if restored != len(load_manifest(MANIFEST).documents):
        raise ValueError("L’archive ne contient pas les 36 éditions historiques.")
    result = ingest(index, sources, extension, document_batch=7, clip_batch=2)
    if len(result.indexed) != len(extension.documents) or result.errors:
        raise ValueError(f"L’indexation de l’extension est incomplète : {result.errors!r}.")
    corpus = load_corpus(index, manifest_path=manifest, extra_equipment=extra)
    original = frozen_partition()
    equipments = {spec.key: spec.equipment_id for spec in combined.documents}
    retained = [
        seed
        for seed in read_seeds(QUESTIONS)
        if original[equipments[(seed.document, seed.version)]] != "test"
    ]
    try:
        mined, mining = make_triplets(index, corpus, retained + seeds, SEED)
    finally:
        unload_query_embedder()
    rows = select_lot(mined, bank, SEED)
    stats = validate(rows, corpus)
    path = args.output / "candidates.jsonl"
    write_jsonl(path, rows)
    summary = {
        "seed": SEED,
        "index_sha256": corpus.index_sha256,
        "extension_sha256": text_sha256(CATALOG),
        "candidates_sha256": sha256_file(path),
        "initial_sha256": INITIAL_SHA,
        "editions": len(combined.documents),
        "new_editions": len(extension.documents),
        "questions_added": len(seeds),
        "partition": corpus.partition,
        "mined_by_split": dict(Counter(row.split for row in mined)),
        "historical_test_candidates": sum(row.split == "test" for row in bank),
        "by_split_family": {
            split: dict(Counter(row.equipment_family for row in rows if row.split == split))
            for split in ("train", "validation", "test")
        },
        "possible_false_negative_exclusions": mining["exclusions"].get(
            "possible_false_negative", 0
        ),
        **stats,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
