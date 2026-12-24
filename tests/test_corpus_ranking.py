import math

import pymupdf
import pytest
import yaml
from eval.run_corpus_ranking import (
    GOLD,
    MANIFEST,
    Gold,
    score,
    text_sha256,
    validate_split,
    verify_sources,
)

from app.corpus.manifest import load_manifest, sha256_file
from app.ingestion.ocr import OCRSettings


def key(number):
    return "synthetic", "v1", 1, str(number)


def test_hash_of_versioned_text_ignores_checkout_line_endings(tmp_path):
    path = tmp_path / "gold.yaml"
    path.write_bytes(b"version: 1\r\nentries: []\r\n")
    windows_hash = text_sha256(path)
    path.write_bytes(b"version: 1\nentries: []\n")
    assert text_sha256(path) == windows_hash


def test_recall_and_graded_ndcg_with_duplicates():
    actual = score([key(2), key(2), key(3), key(4), key(5), key(1)], {key(1): 2, key(2): 1})
    assert actual == pytest.approx({
        "recall_at_5": 0.5,
        "ndcg_at_5": 1 / (3 + 1 / math.log2(3)),
        "mrr_at_10": 1,
    })


def test_mrr_uses_rank_ten_but_not_eleven():
    ranking = [key(number) for number in range(1, 12)]
    assert score(ranking, {key(10): 2}) == {
        "recall_at_5": 0, "ndcg_at_5": 0, "mrr_at_10": 0.1,
    }
    assert score(ranking, {key(11): 2}) == {"recall_at_5": 0, "ndcg_at_5": 0, "mrr_at_10": 0}
    with pytest.raises(ValueError):
        score(ranking, {})


@pytest.fixture
def gold_and_specs():
    gold = Gold.model_validate(yaml.safe_load(GOLD.read_text(encoding="utf-8")))
    specs = {spec.key: spec.model_dump(mode="json") for spec in load_manifest(MANIFEST).documents}
    return gold, specs


def test_gold_splits_cover_manifest_and_keep_revisions_together(gold_and_specs):
    gold, specs = gold_and_specs
    summary = validate_split(gold, specs)
    assert sum(group["editions"] for group in summary.values()) == len(specs) == 36
    assert sum(group["questions"] for group in summary.values()) == len(gold.questions) == 24
    shared = [q for q in gold.questions if len(q.equipment_ids) > 1]
    assert shared and all(q.split == "test" for q in shared)


@pytest.mark.parametrize("error", ["equipment", "label", "edition", "pdf"])
def test_gold_rejects_leaks_and_unknown_editions(gold_and_specs, error):
    gold, specs = gold_and_specs
    question = gold.questions[0]
    if error == "equipment":
        gold.split_equipment["test"].append(question.equipment_ids[0])
    elif error == "label":
        question.split = "test"
    elif error == "edition":
        question.passages[0].document_version = "v99"
    else:
        specs[("compressors_manual_nectar41", "v1")]["sha256"] = specs[
            ("compressors_datasheet_silex70", "v1")
        ]["sha256"]
    with pytest.raises(ValueError):
        validate_split(gold, specs)


def test_verify_sources_checks_content_and_element_in_real_pdf(gold_and_specs, tmp_path):
    gold, specs = gold_and_specs
    question = gold.questions[0]
    gold.questions = [question]
    passage = question.passages[0]
    release = tmp_path / "edition"
    release.mkdir()
    path = release / "source.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 40), passage.excerpt)
        pdf.save(path)
    spec = specs[passage.key[:2]] | {"sha256": sha256_file(path)}
    records = {passage.key[:2]: {"spec": spec, "release": release.name}}
    with pytest.raises(ValueError, match="absente de l’index"):
        verify_sources(gold, records, {}, tmp_path, OCRSettings())
    nodes = {passage.key: (passage.excerpt, "native")}
    verified = verify_sources(gold, records, nodes, tmp_path, OCRSettings())
    assert verified["distinct_passages_checked"] == 1
    passage.excerpt = "extrait inventé"
    with pytest.raises(ValueError, match="Extrait ou provenance"):
        verify_sources(gold, records, nodes, tmp_path, OCRSettings())
