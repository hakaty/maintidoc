"""Streamlit controls for a batch of negatives sharing one positive."""

import sqlite3

import streamlit as st

from eval.reranker.prevalidate import ACCEPT, LABELS, UNCERTAIN
from eval.reranker.review_dataset import Decision, reference
from eval.reranker.review_store import review_groups

DIFFICULTY = {"strong": "forte", "moderate": "moyenne", "weak": "faible", "unknown": "indéterminée"}
BATCH_ACTIONS = {
    "accepted": "Accepter",
    "rejected": "Refuser",
    "needs_correction": "Marquer à corriger",
}


def set_selection(keys, selected):
    for key, value in zip(keys, selected, strict=True):
        st.session_state[key] = value


def render_grouped(visible, store, cursor_key, decisions, recommendations, statuses) -> None:
    groups = review_groups(visible)
    ids = list(groups)
    resume = store.current(cursor_key)
    number = ids.index(resume) if resume in groups else 0
    identifier = ids[number]
    if identifier != resume:
        store.remember(cursor_key, identifier)
    rows = groups[identifier]
    first = rows[0]
    st.caption(f"Groupe {number + 1} sur {len(groups)} · {len(rows)} négatifs")
    st.subheader(first.question)
    with st.container(border=True):
        st.markdown("**Passage positif**")
        st.caption(reference(first.positive_key))
        st.text(first.positive_text)
        st.caption("Indices à vérifier · " + " / ".join(first.answer_anchors))

    def move(offset):
        store.remember(cursor_key, ids[number + offset])

    previous, following = st.columns(2)
    previous.button("Groupe précédent", disabled=number == 0, on_click=move, args=(-1,))
    following.button(
        "Groupe suivant",
        disabled=number + 1 == len(ids),
        on_click=move,
        args=(1,),
    )
    keys = [f"selection-{row.triplet_id}-{row.review_digest}" for row in rows]
    options = [recommendations.get(row.triplet_id) for row in rows]
    suggested = [
        item is not None and item.recommendation == ACCEPT and row.triplet_id not in decisions
        for row, item in zip(rows, options, strict=True)
    ]
    st.subheader("Passages négatifs")
    if any(item and item.recommendation == UNCERTAIN for item in options):
        st.warning("Ce groupe contient des cas incertains. Consultez leur justification.")
    left, right = st.columns(2)
    left.button(
        "Sélectionner les candidats recommandés",
        disabled=not any(suggested),
        on_click=set_selection,
        args=(keys, suggested),
    )
    right.button(
        "Désélectionner tous les candidats",
        on_click=set_selection,
        args=(keys, [False] * len(keys)),
    )
    widths = [1, 3, 2, 4]
    headers = st.columns(widths)
    for column, title in zip(
        headers,
        ("Sélection", "Négatif et source", "Modèle / statut", "Recommandation"),
        strict=True,
    ):
        column.markdown(f"**{title}**")

    selected = []
    for index, (row, key, item) in enumerate(zip(rows, keys, options, strict=True), 1):
        with st.container(border=True):
            check, passage, source, advice = st.columns(widths)
            if check.checkbox(f"Négatif {index}", key=key):
                selected.append(row)
            with passage:
                st.caption(reference(row.negative_key))
                with st.expander(f"Lire le négatif {index}"):
                    st.text(row.negative_text)
            recorded = decisions.get(row.triplet_id, {})
            source.text(
                item.negative_equipment
                if item and item.negative_equipment
                else "Modèle non renseigné"
            )
            source.caption(statuses[recorded.get("decision", "pending")])
            if item:
                icon = ":material/warning:" if item.recommendation == UNCERTAIN else None
                color = {ACCEPT: "green", UNCERTAIN: "orange"}.get(item.recommendation, "red")
                advice.badge(LABELS[item.recommendation], icon=icon, color=color)
                advice.text(item.reason)
                advice.caption(f"Difficulté estimée · {DIFFICULTY[item.difficulty]}")
            else:
                advice.caption("Sans recommandation automatique")

    st.caption(f"{len(selected)} sélectionnés · seuls ces triplets recevront la décision.")
    if any(row.triplet_id in decisions for row in selected):
        st.info(
            "La sélection contient une décision antérieure. "
            "La nouvelle décision s’ajoutera à l’historique."
        )
    with st.form(f"batch-{identifier}", enter_to_submit=False):
        reviewer = st.text_input(
            "Nom ou code du relecteur", value=st.session_state.get("reviewer", ""), max_chars=120
        )
        note = st.text_area(
            "Note de revue",
            max_chars=4000,
            help="Un motif est requis pour un refus ou une correction.",
        )
        actions = st.columns(3)
        submitted = [
            column.form_submit_button(
                f"{label} la sélection", disabled=not selected, width="stretch"
            )
            for column, label in zip(actions, BATCH_ACTIONS.values(), strict=True)
        ]
    if not any(submitted):
        return
    choice = list(BATCH_ACTIONS)[submitted.index(True)]
    # Resume on this group until all its currently visible rows are resolved.
    next_group = (
        ids[number + 1] if len(selected) == len(rows) and number + 1 < len(ids) else identifier
    )
    try:
        decision = Decision(decision=choice, reviewer=reviewer, note=note)
        store.save_many(selected, decision, cursor_key, next_group, mode="grouped")
    except ValueError:
        st.error(
            "Vérifier la sélection et le relecteur. Un refus ou une correction exige un motif."
        )
    except sqlite3.Error:
        st.error("La sauvegarde du groupe a échoué. Aucune décision du lot n’a été enregistrée.")
    else:
        st.session_state["reviewer"] = decision.reviewer
        st.session_state["notice"] = f"{len(selected)} décisions enregistrées · {statuses[choice]}."
        st.session_state["clear_group_selection"] = keys
        st.rerun()
