import csv
from collections import Counter
from dataclasses import replace

import pymupdf
import pytest
from eval.reranker.dataset_schema import Triplet, read_jsonl, triplet_id, write_jsonl
from eval.reranker.mine_hard_negatives import Evidence, possible_answer, select
from eval.reranker.review_dataset import FIELDS, export_review, import_review, require_accepted
from eval.reranker.validate_dataset import (
    E31_SHA,
    CorpusData,
    frozen_partition,
    shared_passages,
    validate,
)
from eval.run_corpus_ranking import GOLD, text_sha256


@pytest.fixture
def case(tmp_path):
    p = Evidence(
        ("manual", "v1", 1, "p"),
        "Le repere indique une pression de quatre unites.",
        "silex70",
        "industrial_compressors",
        "text",
        "native",
    )
    n = Evidence(
        ("sheet", "v1", 1, "n"),
        "Le cadran pedagogique est oriente au nord.",
        "silex70",
        "industrial_compressors",
        "text",
        "native",
    )
    alt = Evidence(
        ("sheet", "v2", 1, "n2"),
        "La maquette porte un cadre noir sur le volet.",
        "silex70",
        "industrial_compressors",
        "text",
        "native",
    )
    held = Evidence(
        ("held", "v2", 1, "h"),
        "Le voyant du simulateur a un motif en losange.",
        "azur40",
        "centrifugal_pumps",
        "text",
        "native",
    )
    path = tmp_path / "source.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 50), p.text)
        pdf.save(path)
    corpus = CorpusData(
        {item.key: item for item in (p, n, alt, held)},
        {p.key[:2]: path},
        {item.key[:2]: str(number) for number, item in enumerate((p, n, alt, held))},
        frozen_partition(),
    )
    question = "Quelle pression est indiquee sur le repere de la maquette Silex 70 ?"
    row = Triplet(
        triplet_id=triplet_id(question, p.key, n.key),
        question=question,
        positive_text=p.text,
        positive_document_id=p.key[0],
        positive_document_version=p.key[1],
        positive_page=p.key[2],
        positive_element_id=p.key[3],
        negative_text=n.text,
        negative_document_id=n.key[0],
        negative_document_version=n.key[1],
        negative_page=n.key[2],
        negative_element_id=n.key[3],
        equipment_family=p.family,
        equipment_group_id=p.equipment,
        category="pressure",
        negative_type="adjacent_evidence",
        split="train",
        negative_rank=2,
        answer_anchors=["quatre unites"],
        negative_reason="Même maquette, autre fiche.",
    )
    return corpus, row, p, n, alt, held


def test_jsonl_round_trip_and_invalid_schema(case, tmp_path):
    _, row, *_ = case
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, [row])
    assert read_jsonl(path) == [row]
    path.write_text(row.model_copy(update={"negative_page": 0}).model_dump_json(), encoding="utf8")
    with pytest.raises(ValueError, match="ligne 1"):
        read_jsonl(path)


def test_real_pdf_and_valid_reference(case):
    corpus, row, *_ = case
    stats = validate([row], corpus)
    assert stats["validated"] == 1 and stats["by_split"] == {"train": 1}


@pytest.mark.parametrize(
    "field,value",
    [
        ("positive_document_id", "unpublished"),
        ("positive_page", 2),
        ("positive_element_id", "unknown"),
        ("positive_text", "Un extrait différent."),
    ],
)
def test_invalid_reference_or_passage_is_rejected(case, field, value):
    corpus, row, *_ = case
    with pytest.raises(ValueError):
        validate([row.model_copy(update={field: value})], corpus)


def test_duplicate_and_near_duplicate_questions_are_rejected(case):
    corpus, row, p, _, alt, _ = case
    with pytest.raises(ValueError, match="dupliqué"):
        validate([row, row], corpus)
    question = row.question.replace(" ?", " en classe ?")
    duplicate = row.model_copy(
        update={
            "triplet_id": triplet_id(question, p.key, alt.key),
            "question": question,
            "negative_document_version": "v2",
            "negative_element_id": "n2",
            "negative_text": alt.text,
        }
    )
    with pytest.raises(ValueError, match="quasi dupliquées"):
        validate([row, duplicate], corpus)


def test_held_out_negative_rejected_in_train(case):
    corpus, row, p, _, _, held = case
    leaked = row.model_copy(
        update={
            "triplet_id": triplet_id(row.question, p.key, held.key),
            "negative_document_id": "held",
            "negative_document_version": "v2",
            "negative_element_id": "h",
            "negative_text": held.text,
        }
    )
    with pytest.raises(ValueError, match="Fuite"):
        validate([leaked], corpus)


def test_equipment_versions_stay_within_e31_split(case):
    corpus, _, _, n, alt, held = case
    assert corpus.split(n.key) == corpus.split(alt.key) == "train"
    assert corpus.split(held.key) == "test"
    assert frozen_partition()["brume90"] == "validation"


def test_frozen_e31_test_is_unchanged():
    assert text_sha256(GOLD) == E31_SHA
    assert {eq for eq, split in frozen_partition().items() if split == "test"} == {
        "azur40",
        "azur42",
        "nectar41",
        "nectar43",
    }


def test_common_caption_is_quarantined_on_both_sides(case):
    corpus, row, _, n, _, held = case
    corpus.evidence[held.key] = replace(held, text=n.text)
    assert shared_passages(corpus) == {n.key, held.key}
    with pytest.raises(ValueError, match="Passage dupliqué"):
        validate([row], corpus)


def test_answer_in_candidate_is_queued_as_possible_false_negative(case):
    corpus, row, p, n, _, _ = case
    risky = replace(n, text="On lit une valeur de quatre unités sur la feuille figure.")
    assert possible_answer(p, risky, row.answer_anchors)
    possible = set()
    removed = Counter()
    selected = select(
        [(n.key, 0.8)],
        corpus.evidence | {n.key: risky},
        p,
        row.answer_anchors,
        ["silex70"],
        3,
        removed,
        possible,
    )
    assert not selected and possible == {n.key} and removed["possible_false_negative"] == 1


def test_seed_makes_hybrid_ties_reproducible(case):
    corpus, row, p, n, alt, _ = case

    def run(ranking):
        return select(
            ranking,
            corpus.evidence,
            p,
            row.answer_anchors,
            ["silex70"],
            42,
            Counter(),
            set(),
        )

    assert run([(n.key, 0.8), (alt.key, 0.8)]) == run([(alt.key, 0.8), (n.key, 0.8)])


@pytest.mark.parametrize("decision", ["accepted", "rejected", "needs_correction"])
def test_review_export_import_and_tamper_check(case, tmp_path, decision):
    _, row, *_ = case
    source = tmp_path / "review.csv"
    export_review(source, [row])
    with source.open(encoding="utf-8-sig", newline="") as stream:
        (values,) = csv.DictReader(stream)
    assert values["decision"] == "pending" and values["negative_text"] == row.negative_text
    values.update(decision=decision, reviewer="fictional-reviewer", note="Décision simulée.")

    def rewrite():
        with source.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerow(values)

    rewrite()
    (reviewed,) = import_review(source, [row])
    assert reviewed.annotation_status == decision and reviewed.review_digest == row.review_digest
    values["negative_text"] = "Modifié après l’export."
    rewrite()
    with pytest.raises(ValueError, match="modifié"):
        import_review(source, [row])


@pytest.mark.parametrize("status", ["pending", "needs_correction", "rejected"])
def test_only_accepted_rows_pass_training_gate(case, status):
    _, row, *_ = case
    with pytest.raises(ValueError, match="accepté"):
        require_accepted([row.model_copy(update={"annotation_status": status})])
    require_accepted([row.model_copy(update={"annotation_status": "accepted"})])
