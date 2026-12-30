"""Standalone Streamlit interface for on-device human review."""

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

import streamlit as st

from eval.reranker.dataset_schema import read_jsonl
from eval.reranker.prevalidate import (
    LABELS,
    read_recommendations,
    recommendation_csv,
    recommendation_jsonl,
    statistics,
)
from eval.reranker.review_dataset import Decision, reference
from eval.reranker.review_grouped import render_grouped
from eval.reranker.review_store import (
    ReviewStore,
    accepted_jsonl,
    dataset_identity,
    decision_csv,
    history_csv,
    review_group_id,
    review_groups,
)

SPLITS = {"train": "Apprentissage", "validation": "Validation", "test": "Test"}
STATUSES = {
    "pending": "En attente",
    "accepted": "Accepté",
    "rejected": "Refusé",
    "needs_correction": "À corriger",
}
MODES = {"individual": "Validation individuelle", "grouped": "Validation groupée"}
DEFAULT_DATASET = Path("exports/e32-fix/candidates.jsonl")
DEFAULT_ADVICE = Path("exports/e32-final-assisted/recommendations.jsonl")


@st.cache_data(show_spinner=False, max_entries=4)
def load_advice(path: Path, signature: tuple[int, int], digests: dict[str, str]):
    return read_recommendations(path, digests)


@st.cache_data(show_spinner=False)
def load(path: str, signature: tuple[int, int]):
    rows = read_jsonl(Path(path))
    return rows, *dataset_identity(rows)


def render_passage(column, title, key, text):
    with column, st.container(border=True):
        st.subheader(title)
        st.caption(reference(key))
        st.text(text)


def render_dashboard(report):
    st.subheader("Tableau de bord de la revue")
    headline = (
        ("Triplets", report["triplets"]),
        ("Questions", report["questions"]),
        ("Groupes", report["groups"]),
        ("Analysés automatiquement", report["analyzed"]),
    )
    badges = [(label, report["recommendations"].get(key, 0)) for key, label in LABELS.items()]
    badges.append(("Acceptés par un humain", report["human"]["accepted"]))
    for metrics in (headline, badges):
        for column, (label, value) in zip(st.columns(4), metrics, strict=True):
            column.metric(label, value)
    st.caption(
        f"{report['remaining_before_800']} acceptations manquantes avant 800 · "
        f"{report['groups_remaining']} groupes encore à vérifier"
    )
    for column, (split, label) in zip(st.columns(3), SPLITS.items(), strict=True):
        counts = Counter()
        for equipments in report["coverage"].get(split, {}).values():
            for statuses in equipments.values():
                counts.update(statuses)
        total = counts.total()
        resolved = counts["accepted"] + counts["rejected"]
        column.progress(
            resolved / total if total else 0, text=f"{label} · {resolved}/{total} traités"
        )
    if report["lost_coverage"]:
        st.warning(
            "Couverture perdue après refus · "
            + ", ".join(
                f"{SPLITS[split]} / {family} / {equipment}"
                for split, family, equipment in report["lost_coverage"]
            )
        )


def render(dataset_path: Path, state_path: Path, recommendations_path: Path | None = None) -> None:
    st.set_page_config(page_title="Revue des triplets · MaintiDoc", layout="wide")
    st.title("Revue des triplets MaintiDoc")
    try:
        stat = dataset_path.stat()
        rows, dataset, digests = load(str(dataset_path), (stat.st_mtime_ns, stat.st_size))
        store = ReviewStore(state_path)
        decisions = store.latest(digests)
        resume_id = store.current(dataset)
        recommendations = {}
        if recommendations_path is not None:
            rec_stat = recommendations_path.stat()
            recommendations = load_advice(
                recommendations_path, (rec_stat.st_mtime_ns, rec_stat.st_size), digests
            )
    except (OSError, ValueError, sqlite3.Error) as error:
        st.error(str(error))
        st.stop()

    positions = {row.triplet_id: row for row in rows}
    remembered = positions.get(resume_id)
    group_cursor = dataset + ":grouped"
    mode_cursor = dataset + ":mode"
    groups = review_groups(rows)

    def remember_mode():
        mode = st.session_state["review_mode"]
        store.remember(mode_cursor, mode)
        if mode == "grouped":
            group = groups.get(store.current(group_cursor), [])
            target = group[0] if group else positions.get(store.current(dataset))
        else:
            target = positions.get(store.current(dataset))
        if target:
            st.session_state["split"] = target.split

    if st.session_state.get("dataset") != dataset:
        st.session_state["dataset"] = dataset
        st.session_state["cursor"] = resume_id
        st.session_state["split"] = remembered.split if remembered else rows[0].split
        st.session_state["status_filter"] = "all"
        mode = store.current(mode_cursor) or ("grouped" if recommendations else "individual")
        st.session_state["review_mode"] = mode
        if mode == "grouped" and (group := groups.get(store.current(group_cursor))):
            st.session_state["split"] = group[0].split
    for key in st.session_state.pop("clear_group_selection", []):
        st.session_state[key] = False

    def status(row):
        return decisions.get(row.triplet_id, {}).get("decision", "pending")

    stats = Counter(status(row) for row in rows)
    mode = st.sidebar.radio(
        "Mode de revue",
        list(MODES),
        format_func=MODES.get,
        key="review_mode",
        on_change=remember_mode,
    )
    report = statistics(rows, recommendations, decisions)
    if mode == "grouped" or recommendations:
        render_dashboard(report)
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
            export_items = [
                (
                    "Historique humain · CSV",
                    history_csv(store.history(digests)),
                    "historique-humain.csv",
                    "text/csv",
                ),
                (
                    "Statistiques · JSON",
                    json.dumps(report, ensure_ascii=False, indent=2),
                    "statistiques.json",
                    "application/json",
                ),
            ]
            if recommendations:
                export_items.extend(
                    [
                        (
                            "Recommandations · JSONL",
                            recommendation_jsonl(recommendations),
                            "recommandations.jsonl",
                            "application/x-ndjson",
                        ),
                        (
                            "Recommandations · CSV",
                            recommendation_csv(recommendations),
                            "recommandations.csv",
                            "text/csv",
                        ),
                    ]
                )
            for label, data, filename, mime in export_items:
                st.download_button(label, data, file_name=filename, mime=mime, on_click="ignore")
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
    if notice := st.session_state.pop("notice", None):
        st.success(notice)
    if mode == "grouped":
        visible_groups = {review_group_id(row) for row in visible}
        render_grouped(
            [
                row
                for identifier, group in groups.items()
                if identifier in visible_groups
                for row in group
            ],
            store,
            group_cursor,
            decisions,
            recommendations,
            STATUSES,
        )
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

    if advice := recommendations.get(current.triplet_id):
        st.text(f"Recommandation · {LABELS[advice.recommendation]} · {advice.reason}")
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
    with st.form(
        f"decision-{current.triplet_id}-{recorded.get('sequence', 0)}", enter_to_submit=False
    ):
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
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--state", type=Path, default=Path("exports/e32-fix/review.sqlite3"))
    parser.add_argument("--recommendations", type=Path)
    args = parser.parse_args()
    if (
        args.recommendations is None
        and args.dataset == DEFAULT_DATASET
        and DEFAULT_ADVICE.is_file()
    ):
        args.recommendations = DEFAULT_ADVICE
    render(args.dataset, args.state, args.recommendations)


if __name__ == "__main__":
    main()
