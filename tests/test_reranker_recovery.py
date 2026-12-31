import json
import sqlite3
from argparse import Namespace
from dataclasses import dataclass, field

import pymupdf
import pytest
from eval.reranker import auto_dataset, recovery
from eval.reranker.auto_judge import SourceAudit
from eval.reranker.dataset_schema import Triplet, triplet_id, write_jsonl
from eval.reranker.mine_hard_negatives import Evidence
from eval.reranker.recovery import confirmed_quote, diagnose, quote_state, restore_agreements
from eval.reranker.recovery_facts import Fact, distinguishable, pairs, same_answer
from eval.reranker.validate_dataset import CorpusData


@dataclass
class CorpusBuilder:
    tmp_path: object
    evidence: dict = field(default_factory=dict)
    pdfs: dict = field(default_factory=dict)
    hashes: dict = field(default_factory=dict)
    partition: dict = field(default_factory=dict)
    _count: int = 0

    def doc(self, doc_id, text, *, equipment, split, version="v1", page=1, family="demo_family"):
        self._count += 1
        key = (doc_id, version, page, f"elem-{self._count}")
        path = self.tmp_path / f"{doc_id}-{version}-{page}.pdf"
        if not path.is_file():
            with pymupdf.open() as pdf:
                pdf.new_page().insert_text((30, 50), text, fontsize=12)
                pdf.save(path)
        self.evidence[key] = Evidence(key, text, equipment, family, "text", "native")
        self.pdfs[key[:2]] = path
        self.hashes[key[:2]] = f"hash-{doc_id}-{version}"
        self.partition[equipment] = split
        return key

    def corpus(self) -> CorpusData:
        return CorpusData(
            dict(self.evidence), dict(self.pdfs), dict(self.hashes), dict(self.partition)
        )

    def audit(self) -> SourceAudit:
        return SourceAudit(self.corpus())


def make_row(
    question,
    positive_key,
    negative_key,
    audit,
    *,
    split,
    equipment,
    anchors,
    negative_type="other_model",
):
    return Triplet(
        triplet_id=triplet_id(question, positive_key, negative_key),
        question=question,
        positive_text=audit.corpus.evidence[positive_key].text,
        positive_document_id=positive_key[0],
        positive_document_version=positive_key[1],
        positive_page=positive_key[2],
        positive_element_id=positive_key[3],
        negative_text=audit.corpus.evidence[negative_key].text,
        negative_document_id=negative_key[0],
        negative_document_version=negative_key[1],
        negative_page=negative_key[2],
        negative_element_id=negative_key[3],
        equipment_family="demo_family",
        equipment_group_id=equipment,
        category="technical",
        negative_type=negative_type,
        split=split,
        answer_anchors=anchors,
        negative_rank=1,
        negative_reason="Fixture de test.",
    )


# ---------------------------------------------------------------------------
# quote_state: citation absente / non vérifiable dans le PDF
# ---------------------------------------------------------------------------


@pytest.fixture
def quote_env(tmp_path):
    builder = CorpusBuilder(tmp_path)
    positive_key = builder.doc(
        "manual",
        "Le repère orange signale la cuve. Un détail secondaire est noté.",
        equipment="demo1",
        split="train",
    )
    negative_key = builder.doc(
        "other", "Une maquette différente.", equipment="demo2", split="train"
    )
    audit = builder.audit()
    row = make_row(
        "Quel repère signale la cuve ?",
        positive_key,
        negative_key,
        audit,
        split="train",
        equipment="demo1",
        anchors=["repère orange"],
    )
    return row, audit


def test_quote_state_flags_missing_or_unverifiable_citation(quote_env):
    row, audit = quote_env
    assert quote_state(row, None, audit) == "empty"
    assert quote_state(row, {"quote": ""}, audit) == "empty"
    absent = {"quote": "Phrase absente du passage."}
    assert quote_state(row, absent, audit) == "not_in_extracted_passage"
    forged = row.model_copy(
        update={"positive_text": row.positive_text + " Ajout fictif jamais imprimé."}
    )
    forged_vote = {"quote": "Ajout fictif jamais imprimé."}
    assert quote_state(forged, forged_vote, audit) == "not_in_pdf"
    assert quote_state(row, {"quote": "détail secondaire"}, audit) == "missing_answer_anchor"
    assert quote_state(row, {"quote": "repère orange"}, audit) == "verified"


def test_diagnose_aggregates_uncertain_causes_without_calling_models(quote_env):
    row, audit = quote_env
    uncertain = [
        {
            "triplet": row.model_dump(mode="json"),
            "automatic": {
                "reason": "Désaccord entre l’analyse et la contre-expertise.",
                "primary": {"positive": "P", "negative": "H", "quote": "repère orange"},
                "challenge": {"positive": "P", "negative": "E", "quote": "repère orange"},
            },
        }
    ]
    report = diagnose(uncertain, audit)
    assert report["cases"] == 1
    assert report["new_ollama_calls"] == 0
    assert report["decisions"]["Désaccord entre l’analyse et la contre-expertise."] == 1
    assert report["vote_differences"]["negative_disagreements_involving_easy"] == 1


# ---------------------------------------------------------------------------
# restore_agreements: désaccord des modèles, doublon, test protégé
# ---------------------------------------------------------------------------


def test_restore_agreements_requires_both_models_to_agree_and_a_confirmed_quote(tmp_path):
    builder = CorpusBuilder(tmp_path)
    positive_key = builder.doc(
        "manual", "Le repère orange signale la cuve test.", equipment="demo1", split="train"
    )
    negative_key = builder.doc(
        "other", "Une maquette différente.", equipment="demo2", split="train"
    )
    audit = builder.audit()
    agreed = make_row(
        "Quel repère signale la cuve test ?",
        positive_key,
        negative_key,
        audit,
        split="train",
        equipment="demo1",
        anchors=["repère orange"],
    )
    disagreed = make_row(
        "Quel autre repère signale la cuve test ?",
        positive_key,
        negative_key,
        audit,
        split="train",
        equipment="demo1",
        anchors=["repère orange"],
    )
    seed = (positive_key[0], positive_key[1], positive_key[2], ["repère orange"], "")
    seeds = {agreed.question: seed, disagreed.question: seed}

    def entry(row, *, primary_negative, challenge_negative):
        return {
            "triplet": row.model_dump(mode="json"),
            "automatic": {
                "status": "UNCERTAIN",
                "deterministic": "verified",
                "primary": {
                    "positive": "P",
                    "negative": primary_negative,
                    "quote": "repère orange",
                },
                "challenge": {
                    "positive": "P",
                    "negative": challenge_negative,
                    "quote": "repère orange",
                },
            },
        }

    uncertain = [
        entry(agreed, primary_negative="H", challenge_negative="H"),
        entry(disagreed, primary_negative="H", challenge_negative="E"),
    ]

    restored = restore_agreements(uncertain, [], audit, seeds, {})

    assert [row.triplet_id for row, _ in restored] == [agreed.triplet_id]
    kept = restored[0][1]
    assert kept["automatic"]["method"] == "cached_consensus_exact_pdf_quote"
    assert kept["automatic"]["previous_status"] == "UNCERTAIN"


def test_restore_agreements_never_touches_protected_test_split(tmp_path):
    builder = CorpusBuilder(tmp_path)
    positive_key = builder.doc(
        "manual", "Le repère orange de la banque test.", equipment="demo1", split="test"
    )
    negative_key = builder.doc(
        "other", "Une maquette différente.", equipment="demo2", split="test"
    )
    audit = builder.audit()
    row = make_row(
        "Quel repère figure dans la banque test ?",
        positive_key,
        negative_key,
        audit,
        split="test",
        equipment="demo1",
        anchors=["repère orange"],
    )
    seed = (positive_key[0], positive_key[1], positive_key[2], ["repère orange"], "")
    seeds = {row.question: seed}
    uncertain = [
        {
            "triplet": row.model_dump(mode="json"),
            "automatic": {
                "status": "UNCERTAIN",
                "deterministic": "verified",
                "primary": {"positive": "P", "negative": "H", "quote": "repère orange"},
                "challenge": {"positive": "P", "negative": "H", "quote": "repère orange"},
            },
        }
    ]

    assert restore_agreements(uncertain, [], audit, seeds, {}) == []


def test_confirmed_quote_rejects_missing_or_unsupported_citation(tmp_path):
    builder = CorpusBuilder(tmp_path)
    positive_key = builder.doc(
        "manual", "Le repère orange signale la cuve.", equipment="demo1", split="train"
    )
    negative_key = builder.doc(
        "other", "Une maquette différente.", equipment="demo2", split="train"
    )
    audit = builder.audit()
    row = make_row(
        "Quel repère signale la cuve ?",
        positive_key,
        negative_key,
        audit,
        split="train",
        equipment="demo1",
        anchors=["repère orange"],
    )
    no_seed = confirmed_quote(row, audit, {})
    assert no_seed is None
    mismatched_seed = (positive_key[0], positive_key[1], positive_key[2], ["autre indice"], "")
    mismatched_anchor = confirmed_quote(row, audit, {row.question: mismatched_seed})
    assert mismatched_anchor is None
    unsupported_seed = (
        positive_key[0],
        positive_key[1],
        positive_key[2],
        ["repère orange"],
        "Citation jamais imprimée dans ce passage.",
    )
    unsupported_quote = confirmed_quote(row, audit, {row.question: unsupported_seed})
    assert unsupported_quote is None
    supported_seed = (
        positive_key[0],
        positive_key[1],
        positive_key[2],
        ["repère orange"],
        "Le repère orange signale la cuve.",
    )
    supported = confirmed_quote(row, audit, {row.question: supported_seed})
    assert supported == "Le repère orange signale la cuve."


# ---------------------------------------------------------------------------
# recovery_facts: faux négatif, doublon, fuite entre questions
# ---------------------------------------------------------------------------


def test_distinguishable_rejects_a_candidate_that_could_itself_answer_the_question(tmp_path):
    builder = CorpusBuilder(tmp_path)
    positive_key = builder.doc(
        "manual", "Le code Q-17 identifie la cuve.", equipment="demo1", split="train"
    )
    safe_negative_key = builder.doc(
        "other-manual", "Le code Q-20 identifie une autre cuve.", equipment="demo2", split="train"
    )
    leaking_text = "Ce document mentionne aussi le code Q-17 par erreur."
    leaking_negative_key = builder.doc(
        "leak-manual", leaking_text, equipment="demo3", split="train"
    )
    audit = builder.audit()
    positive = Fact(
        source=audit.corpus.evidence[positive_key],
        slot="code",
        answer="Q-17",
        question="Quel code identifie la cuve ?",
        quote="Le code Q-17 identifie la cuve.",
        role="manual",
    )
    safe_candidate = Fact(
        source=audit.corpus.evidence[safe_negative_key],
        slot="code",
        answer="Q-20",
        question="Quel code identifie l’autre cuve ?",
        quote="Le code Q-20 identifie une autre cuve.",
        role="manual",
    )
    leaking_candidate = Fact(
        source=audit.corpus.evidence[leaking_negative_key],
        slot="code",
        answer="Q-21",
        question="Quel code est mentionné par erreur ?",
        quote=leaking_text,
        role="manual",
    )

    assert distinguishable(positive, safe_candidate, audit) is True
    assert distinguishable(positive, leaking_candidate, audit) is False


def test_pairs_drops_duplicate_answers_and_cross_split_question_leaks(tmp_path):
    builder = CorpusBuilder(tmp_path)
    first_key = builder.doc(
        "manual-v1", "Le code Q-17 identifie la cuve.", equipment="demo1", split="train"
    )
    contrast_key = builder.doc(
        "other-manual", "Le code Q-20 identifie une autre cuve.", equipment="demo2", split="train"
    )
    leaked_key = builder.doc(
        "leaked-manual",
        "Le code Q-30 figure sur une troisième fiche.",
        equipment="demo3",
        split="train",
    )
    audit = builder.audit()

    def fact(key, slot, answer, question):
        return Fact(
            source=audit.corpus.evidence[key],
            slot=slot,
            answer=answer,
            question=question,
            quote=audit.corpus.evidence[key].text,
            role="manual",
        )

    prefix = "Demo (manuel, édition v1) : "
    first = fact(first_key, "code", "Q-17", prefix + "Quel code identifie la cuve ?")
    duplicate = fact(first_key, "code", "Q-17", prefix + "Quel code revient sur la même fiche ?")
    contrastable = fact(contrast_key, "code", "Q-20", prefix + "Quel code identifie l’autre cuve ?")
    leaked = fact(leaked_key, "code", "Q-30", prefix + "Quel code identifie la cuve ?")

    result = pairs([first, contrastable], [], [], audit)
    assert {row.question for row, _, _ in result} == {first.question, contrastable.question}

    result_with_duplicate = pairs([first, contrastable, duplicate], [], [], audit)
    questions_used = {row.question for row, _, _ in result_with_duplicate}
    assert duplicate.question not in questions_used

    result_with_leak = pairs([leaked, contrastable], [], [first.question], audit)
    assert leaked.question not in {row.question for row, _, _ in result_with_leak}


def test_same_answer_requires_comparable_length_and_shared_wording():
    assert same_answer("Q-17", "Q-17") is True
    assert same_answer("Q-17", "Q-20") is False
    assert same_answer("deux points bleus", "deux") is False


# ---------------------------------------------------------------------------
# recovery.build_result: préservation du lot + des annotations humaines,
# et immutabilité du test historique
# ---------------------------------------------------------------------------


@dataclass
class RecoveryEnv:
    args: Namespace
    preserved_train: Triplet
    preserved_test: Triplet
    human_candidate: Triplet
    corpus: CorpusData


def build_recovery_env(tmp_path, monkeypatch, *, mutate_historical_test):
    builder = CorpusBuilder(tmp_path)

    train_pos = builder.doc(
        "train-pos", "Fiche d’apprentissage. Repère vert.", equipment="demo1", split="train"
    )
    train_neg = builder.doc(
        "train-neg", "Une autre fiche, sans rapport.", equipment="demo1b", split="train"
    )
    test_pos = builder.doc(
        "test-pos", "Historique protégé. Indice bleu.", equipment="demo2", split="test"
    )
    test_neg = builder.doc(
        "test-neg", "Autre passage test, hors sujet.", equipment="demo2b", split="test"
    )
    human_pos = builder.doc(
        "human-pos", "Candidat humain. Repère violet.", equipment="demo3", split="train"
    )
    human_neg = builder.doc(
        "human-neg", "Négatif humain, hors sujet.", equipment="demo3b", split="train"
    )
    corpus = builder.corpus()
    audit = SourceAudit(corpus)

    preserved_train = make_row(
        "Quel repère figure sur la fiche d’apprentissage ?",
        train_pos,
        train_neg,
        audit,
        split="train",
        equipment="demo1",
        anchors=["repère vert"],
    )
    preserved_test = make_row(
        "Quel indice figure dans l’historique protégé ?",
        test_pos,
        test_neg,
        audit,
        split="test",
        equipment="demo2",
        anchors=["indice bleu"],
    )
    human_candidate = make_row(
        "Quel repère figure sur le candidat humain ?",
        human_pos,
        human_neg,
        audit,
        split="train",
        equipment="demo3",
        anchors=["repère violet"],
    )

    historical_path = tmp_path / "historical.jsonl"
    write_jsonl(historical_path, [preserved_test])

    mutated_reason = "Version modifiée après la banque historique."
    stored_test_row = (
        preserved_test.model_copy(update={"negative_reason": mutated_reason})
        if mutate_historical_test
        else preserved_test
    )

    previous_dir = tmp_path / "previous"
    previous_dir.mkdir()
    auto_validated_path = previous_dir / "dataset_auto_validated.jsonl"

    def record(row):
        return json.dumps(
            {
                "triplet": row.model_dump(mode="json"),
                "automatic": {"status": "AUTO_ACCEPTED", "method": "fixture"},
                "human": {"status": "pending", "provenance": None},
            },
            ensure_ascii=False,
        )

    auto_validated_path.write_text(
        "\n".join([record(preserved_train), record(stored_test_row)]) + "\n", encoding="utf-8"
    )
    uncertain_path = previous_dir / "uncertain.jsonl"
    uncertain_path.write_text("", encoding="utf-8")

    dataset_path = tmp_path / "candidates.jsonl"
    write_jsonl(dataset_path, [human_candidate])

    state_backup = tmp_path / "review.sqlite3"
    with sqlite3.connect(state_backup) as db:
        db.executescript(
            "CREATE TABLE decisions (sequence INTEGER, triplet_id TEXT, "
            "digest TEXT, decision TEXT);"
        )
        db.execute(
            "INSERT INTO decisions VALUES (1, ?, ?, 'accepted')",
            (human_candidate.triplet_id, human_candidate.review_digest),
        )

    output_dir = tmp_path / "output"

    monkeypatch.setattr(auto_dataset, "CANDIDATES_SHA", auto_dataset.sha256_file(dataset_path))
    monkeypatch.setattr(auto_dataset, "INITIAL_SHA", auto_dataset.sha256_file(historical_path))
    monkeypatch.setattr(recovery, "PREVIOUS_SHA", recovery.sha256_file(auto_validated_path))
    monkeypatch.setattr(recovery, "UNCERTAIN_SHA", recovery.sha256_file(uncertain_path))
    monkeypatch.setattr(recovery, "load_review_corpus", lambda args: corpus)
    monkeypatch.setattr(recovery, "fact_inputs", lambda: ([], {}))

    args = Namespace(
        dataset=dataset_path,
        previous=previous_dir,
        historical=historical_path,
        state_backup=state_backup,
        output=output_dir,
        development=False,
        schema="maintidoc_corpus_evalfixture",
        root=tmp_path / "unused-root",
        manifest=tmp_path / "unused-manifest.json",
        lot_manifest=None,
    )
    return RecoveryEnv(args, preserved_train, preserved_test, human_candidate, corpus)


def test_build_result_preserves_prior_lot_and_human_acceptance(tmp_path, monkeypatch):
    env = build_recovery_env(tmp_path, monkeypatch, mutate_historical_test=False)

    report = recovery.build_result(env.args)

    assert report["historical_auto_preserved"] == 2
    assert report["accepted_by_human_distinct"] == 1
    assert report["human_only_added"] == 1

    test_path = env.args.output / "test.jsonl"
    test_rows = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines()]
    assert len(test_rows) == 1
    assert test_rows[0]["triplet"] == env.preserved_test.model_dump(mode="json")

    human_path = env.args.output / "human_reviewed.jsonl"
    human_reviewed = [
        json.loads(line) for line in human_path.read_text(encoding="utf-8").splitlines()
    ]
    human_ids = [row["triplet"]["triplet_id"] for row in human_reviewed]
    assert human_ids == [env.human_candidate.triplet_id]
    assert all(row["human"]["status"] == "accepted" for row in human_reviewed)


def test_build_result_rejects_a_mutated_historical_test_triplet(tmp_path, monkeypatch):
    env = build_recovery_env(tmp_path, monkeypatch, mutate_historical_test=True)

    with pytest.raises(ValueError, match="historique"):
        recovery.build_result(env.args)
