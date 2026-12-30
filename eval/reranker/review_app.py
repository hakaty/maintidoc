"""Standalone Streamlit interface for on-device human review."""

import argparse
import sqlite3
from collections import Counter
from pathlib import Path

import streamlit as st

from eval.reranker.dataset_schema import read_jsonl
from eval.reranker.review_dataset import Decision, reference
from eval.reranker.review_store import ReviewStore, accepted_jsonl, dataset_identity, decision_csv

SPLITS = {"train": "Apprentissage", "validation": "Validation", "test": "Test"}
STATUSES = {
    "pending": "En attente",
    "accepted": "Accepté",
    "rejected": "Refusé",
    "needs_correction": "À corriger",
}


@st.cache_data(show_spinner=False)
def load(path: str, signature: tuple[int, int]):
    rows = read_jsonl(Path(path))
    return rows, *dataset_identity(rows)


def render_passage(column, title, key, text):
    with column, st.container(border=True):
        st.subheader(title)
        st.caption(reference(key))
        st.text(text)


def render(dataset_path: Path, state_path: Path) -> None:
    st.set_page_config(page_title="Revue des triplets · MaintiDoc", layout="wide")
    st.title("Revue des triplets MaintiDoc")
    try:
        stat = dataset_path.stat()
        rows, dataset, digests = load(str(dataset_path), (stat.st_mtime_ns, stat.st_size))
        store = ReviewStore(state_path)
        decisions = store.latest(digests)
        resume_id = store.current(dataset)
    except (OSError, ValueError, sqlite3.Error) as error:
        st.error(str(error))
        st.stop()

    positions = {row.triplet_id: row for row in rows}
    remembered = positions.get(resume_id)
    if st.session_state.get("dataset") != dataset:
        st.session_state["dataset"] = dataset
        st.session_state["cursor"] = resume_id
        st.session_state["split"] = remembered.split if remembered else rows[0].split
        st.session_state["status_filter"] = "all"

    def status(row):
        return decisions.get(row.triplet_id, {}).get("decision", "pending")

    stats = Counter(status(row) for row in rows)
    reviewed = len(rows) - stats["pending"]
    st.progress(reviewed / len(rows), text=f"{reviewed} décisions enregistrées sur {len(rows)}")
    for column, key in zip(st.columns(4), STATUSES, strict=True):
        column.metric(STATUSES[key], stats[key])

    split = st.sidebar.selectbox("Ensemble", list(SPLITS), format_func=SPLITS.get, key="split")
    filters = {"all": "Tous les statuts", **STATUSES}
    filter_status = st.sidebar.selectbox(
        "Statut",
        list(filters),
        format_func=filters.get,
        key="status_filter",
    )
    st.sidebar.caption("Les décisions sont enregistrées localement dès le clic.")
    export_panel = st.sidebar.expander("Exporter", on_change="rerun")
    if export_panel.open:
        with export_panel:
            st.download_button(
                "Triplets acceptés · JSONL",
                accepted_jsonl(rows, decisions),
                file_name="triplets-acceptes.jsonl",
                mime="application/x-ndjson",
                disabled=not stats["accepted"],
                on_click="ignore",
            )
            st.download_button(
                "Feuille de décisions · CSV",
                decision_csv(rows, decisions),
                file_name="revue-triplets.csv",
                mime="text/csv",
                on_click="ignore",
            )
    visible = [
        row
        for row in rows
        if row.split == split and (filter_status == "all" or status(row) == filter_status)
    ]
    if not visible:
        st.info("Aucun triplet dans cette sélection.")
        return
    order = {row.triplet_id: i for i, row in enumerate(visible)}
    number = order.get(st.session_state.get("cursor"), 0)
    current = visible[number]
    if current.triplet_id != st.session_state.get("cursor"):
        store.remember(dataset, current.triplet_id)
        st.session_state["cursor"] = current.triplet_id
    st.caption(
        f"{SPLITS[split]} · {number + 1} sur {len(visible)} · "
        f"{STATUSES[status(current)]} · {current.triplet_id}"
    )
    st.subheader(current.question)
    left, right = st.columns(2)
    render_passage(left, "Passage positif", current.positive_key, current.positive_text)
    render_passage(right, "Négatif candidat", current.negative_key, current.negative_text)
    st.caption(f"{current.negative_reason} Rang hybride {current.negative_rank}.")
    st.caption("Indices à vérifier · " + " / ".join(current.answer_anchors))

    if notice := st.session_state.pop("notice", None):
        st.success(notice)
    previous, following = st.columns(2)
    if previous.button("Précédent", disabled=number == 0):
        next_id = visible[number - 1].triplet_id
        store.remember(dataset, next_id)
        st.session_state["cursor"] = next_id
        st.rerun()
    if following.button("Suivant", disabled=number + 1 == len(visible)):
        next_id = visible[number + 1].triplet_id
        store.remember(dataset, next_id)
        st.session_state["cursor"] = next_id
        st.rerun()

    recorded = decisions.get(current.triplet_id, {})
    with st.form(f"decision-{current.triplet_id}-{recorded.get('sequence', 0)}"):
        reviewer = st.text_input(
            "Nom ou code du relecteur",
            value=st.session_state.get("reviewer", recorded.get("reviewer", "")),
            max_chars=120,
        )
        note = st.text_area(
            "Note de revue",
            value=recorded.get("note", ""),
            max_chars=4000,
            help="Indiquer un motif pour un refus ou une correction.",
        )
        actions = st.columns(3)
        flags = (
            actions[0].form_submit_button("Accepter", type="primary", width="stretch"),
            actions[1].form_submit_button("Refuser", width="stretch"),
            actions[2].form_submit_button("Corriger", width="stretch"),
        )
    if not any(flags):
        return
    selected = ("accepted", "rejected", "needs_correction")[flags.index(True)]
    next_id = visible[number + 1].triplet_id if number + 1 < len(visible) else current.triplet_id
    try:
        decision = Decision(decision=selected, reviewer=reviewer, note=note)
        store.save(current, decision, dataset, next_id)
    except ValueError:
        st.error("Indiquer le relecteur et, pour un refus ou une correction, le motif.")
    except sqlite3.Error:
        st.error("La sauvegarde a échoué. Réessayer avant de quitter ce triplet.")
    else:
        st.session_state["cursor"] = next_id
        st.session_state["reviewer"] = decision.reviewer
        st.session_state["notice"] = f"Décision enregistrée · {STATUSES[selected]}."
        st.rerun()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("exports/e32-fix/candidates.jsonl"))
    parser.add_argument("--state", type=Path, default=Path("exports/e32-fix/review.sqlite3"))
    args = parser.parse_args()
    render(args.dataset, args.state)


if __name__ == "__main__":
    main()
