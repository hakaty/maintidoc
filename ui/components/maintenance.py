"""Render trusted-launcher maintenance workflows without owning decisions or writes."""

import asyncio
from collections.abc import Awaitable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar
from uuid import UUID

import streamlit as st

from app.mcp.config import MaintenanceSettings
from app.orchestration.contracts import Answer, UserContext, local_user_context
from app.orchestration.graph import EQUIPMENT_ID, equipment_candidates, run_request
from app.orchestration.tickets import TicketDraft, TicketOutcome, TicketWorkflow
from ui.components.uploads import (
    MAX_IMAGE_SIZE_BYTES,
    UploadValidationError,
    strip_exif_and_save,
    validate_image_bytes,
)

T = TypeVar("T")
CONSULTATIONS = {
    "Question documentaire": None,
    "Historique": "Consulte l’historique de {}.",
    "Tickets ouverts": "Consulte les tickets ouverts de {}.",
    "Historique et tickets": "Consulte l’historique et les tickets ouverts de {}.",
}
SERVICE_ERRORS = {
    "mcp_unavailable": "Service MCP indisponible. Vérifiez le serveur local et PostgreSQL.",
    "postgres_unavailable": "PostgreSQL indisponible. Vérifiez la base et son schéma.",
    "local_model_timeout": "Le délai du modèle local a été dépassé.",
    "invalid_or_unavailable_model": "Ollama est indisponible ou la réponse du modèle est invalide.",
    "local_model_required": "Vérifiez l’adresse du serveur Ollama local.",
    "retrieval_unavailable": "La recherche documentaire est indisponible.",
}


def _run(operation: Awaitable[T]) -> T | None:
    try:
        return asyncio.run(operation)
    except Exception:  # noqa: BLE001 - never display service exceptions or their inputs
        st.error("Le traitement a été interrompu. Vous pouvez réessayer ou rouvrir le workflow.")
        return None


async def _consult(question: str, context: UserContext, image: bytes | None) -> Answer:
    if image is None:
        return await run_request(question, context)
    with TemporaryDirectory(prefix="maintidoc-photo-") as directory:
        path = strip_exif_and_save(image, Path(directory))
        return await run_request(question, context, path)


def _render_answer(result: Answer) -> None:
    if result.status in {"needs_clarification", "budget_exceeded", "approval_required"}:
        st.warning("La consultation demande une précision ou une action.", icon=":material/info:")
        st.text(result.clarification_question or result.answer)
    elif result.status in {"access_denied", "unavailable", "invalid_request"}:
        st.error(result.answer)
    elif result.answer:
        st.subheader("Réponse")
        st.text(result.answer)
    for code in dict.fromkeys(result.execution_metadata.errors):
        if code in SERVICE_ERRORS:
            st.warning(SERVICE_ERRORS[code])
    if result.equipment_id:
        st.text(f"Équipement identifié : {result.equipment_id}")
    if result.citations:
        st.subheader("Références documentaires")
        for citation in result.citations:
            version = f" · version {citation.document_version}" if citation.document_version else ""
            st.text(f"Page {citation.page}{version} · {citation.element_id}")
    if result.visual_observations:
        st.subheader("Observations visuelles")
        for observation in result.visual_observations:
            st.text(observation)
    if result.equipment_history:
        st.subheader("Historique des interventions · MCP")
        if not result.equipment_history.interventions:
            st.info("Aucune intervention enregistrée.")
        for entry in result.equipment_history.interventions:
            st.text(f"{entry.intervention_date:%d/%m/%Y} · {entry.intervention_id}")
            st.text(entry.description)
    if result.open_tickets:
        st.subheader("Tickets ouverts · MCP")
        if not result.open_tickets.tickets:
            st.info("Aucun ticket ouvert.")
        for ticket in result.open_tickets.tickets:
            state = "Ouvert" if ticket.status == "open" else "En cours"
            st.text(f"{ticket.ticket_id} · {state} · {ticket.title}")
            st.text(ticket.description)
    if result.uncertainties:
        st.subheader("Incertitudes")
        for uncertainty in result.uncertainties:
            st.text(uncertainty)
    execution = result.execution_metadata
    st.caption(f"{execution.mcp_calls} appel(s) MCP · {execution.processing_time:.1f} s")


def _consultation(context: UserContext) -> None:
    action = st.selectbox("Type de consultation", list(CONSULTATIONS))
    template = CONSULTATIONS[action]
    with st.form("maintenance_consult"):
        equipment = st.text_input("Identifiant d’équipement", placeholder="PUMP-001", max_chars=32)
        if template is None:
            question = st.text_area("Question", max_chars=3800)
            upload = st.file_uploader(
                "Photographie facultative", type=["jpg", "jpeg", "png", "webp"],
                max_upload_size=MAX_IMAGE_SIZE_BYTES // (1024 * 1024),
            )
        else:
            question, upload = "", None
        submit = st.form_submit_button("Consulter", type="primary")
    if submit:
        st.session_state.pop("maintenance_answer", None)
        equipment = equipment.strip().upper()
        if (equipment and not EQUIPMENT_ID.fullmatch(equipment)) or (template and not equipment):
            st.warning("Indiquez un seul identifiant d’équipement, par exemple PUMP-001.")
        elif equipment and (equipment_candidates(question) - {equipment}):
            st.warning("La question et le champ équipement désignent des équipements différents.")
        elif not template and not question.strip():
            st.warning("Renseignez la question à poser au workflow.")
        else:
            image = upload.getvalue() if upload else None
            try:
                if image is not None:
                    validate_image_bytes(image)
            except UploadValidationError as exc:
                st.warning(str(exc))
                return
            if template:
                question = template.format(equipment)
            elif equipment and not equipment_candidates(question):
                question = f"{question}\nÉquipement concerné : {equipment}."
            with st.spinner("Consultation par le workflow LangGraph…"):
                st.session_state.maintenance_answer = _run(_consult(question, context, image))
    if result := st.session_state.get("maintenance_answer"):
        _render_answer(result)


def _workflow_id(value: str) -> UUID | None:
    if len(value) != 36:
        return None
    try:
        return UUID(value)
    except ValueError:
        return None


def _open_workflow(workflow_id: UUID) -> None:
    st.session_state.pop("maintenance_feedback", None)
    st.query_params["workflow"] = str(workflow_id)
    st.rerun()


def _feedback(result: TicketOutcome | None) -> None:
    if result is None:
        return
    message = SERVICE_ERRORS.get(result.error_code, result.message)
    if result.status == "created" and result.ticket is not None:
        st.success(f"Ticket créé et confirmé : {result.ticket.ticket_id}")
    elif result.status == "rejected":
        st.info("Brouillon refusé. Aucun ticket créé.")
    elif result.status == "awaiting_approval":
        st.info(
            "Décision enregistrée. Reprise disponible."
            if result.decision
            else "Brouillon en attente d’approbation."
        )
    elif result.status in {"unavailable", "access_denied"}:
        st.error(message)
    else:
        st.warning(message)


def _draft_fields(flow: TicketWorkflow, current: TicketDraft | None = None) -> None:
    content = current.content if current else None
    key = str(current.workflow_id) if current else "new"
    with st.form(f"maintenance_draft_{key}"):
        equipment = st.text_input(
            "Équipement",
            value=content.equipment_id if content else "",
            max_chars=32,
            placeholder="PUMP-001",
        )
        title = st.text_input("Titre", value=content.title if content else "", max_chars=120)
        description = st.text_area(
            "Description",
            value=content.description if content else "",
            max_chars=2000,
        )
        label = (
            "Remplacer et demander une nouvelle approbation" if current else "Créer le brouillon"
        )
        submit = st.form_submit_button(label, type="primary")
    if submit:
        operation = (
            flow.replace(current.workflow_id, equipment, title, description)
            if current
            else flow.start(equipment, title, description)
        )
        with st.spinner("Vérification de l’équipement et préparation du brouillon…"):
            result = _run(operation)
        if result and result.status == "awaiting_approval" and result.workflow_id:
            _open_workflow(result.workflow_id)
        _feedback(result)


def _show_draft(draft: TicketDraft) -> None:
    st.subheader("Contenu exact à approuver")
    st.text(f"Équipement : {draft.content.equipment_id} · {draft.equipment_name}")
    st.text("Statut du ticket proposé : brouillon")
    st.markdown("**Titre**")
    st.code(draft.content.title, language=None, wrap_lines=True)
    st.markdown("**Description**")
    st.code(draft.content.description, language=None, wrap_lines=True)
    if draft.maintenance_references:
        st.text("Références MCP : " + ", ".join(draft.maintenance_references))
    for citation in draft.document_references:
        st.text(citation)
    for uncertainty in draft.uncertainties:
        st.text(uncertainty)


def _apply_decision(flow: TicketWorkflow, review: TicketOutcome, decision=None) -> None:
    label = (
        "Approbation transmise. Vérification et traitement en cours…"
        if decision == "approve"
        else "Reprise du traitement…"
    )
    with st.spinner(label):
        result = _run(flow.resume(review.workflow_id, decision, review.draft if decision else None))
    if result is not None:
        st.session_state.maintenance_feedback = (review.workflow_id, result)
        st.rerun()


def _ticket(flow: TicketWorkflow) -> None:
    values = st.query_params.get_all("workflow")
    workflow_id = _workflow_id(values[0]) if len(values) == 1 else None
    if values and workflow_id is None:
        st.warning("L’identifiant du lien de reprise est invalide.")
    if workflow_id is None:
        with st.form("maintenance_open"):
            candidate = st.text_input("Identifiant du workflow", max_chars=36)
            if st.form_submit_button("Rouvrir le workflow"):
                found = _workflow_id(candidate.strip())
                if found:
                    _open_workflow(found)
                st.warning("Saisissez l’identifiant complet du workflow.")
        st.subheader("Demander un brouillon")
        _draft_fields(flow)
        return

    st.caption(f"Workflow : {workflow_id}")
    if st.button("Nouveau brouillon"):
        st.session_state.pop("maintenance_feedback", None)
        del st.query_params["workflow"]
        st.rerun()
    review = _run(flow.review(workflow_id))
    if review is None:
        return
    _feedback(review)
    last_id, last_outcome = st.session_state.pop("maintenance_feedback", (None, None))
    if last_id == workflow_id and last_outcome.status not in {review.status, "created", "rejected"}:
        _feedback(last_outcome)
    if review.draft is not None:
        _show_draft(review.draft)
    if review.status == "awaiting_approval":
        if review.decision is None and review.draft is not None:
            approve, reject = st.columns(2)
            if approve.button("Approuver", type="primary", key=f"approve_{workflow_id}"):
                _apply_decision(flow, review, "approve")
            if reject.button("Refuser", key=f"reject_{workflow_id}"):
                _apply_decision(flow, review, "reject")
        elif st.button("Reprendre la décision enregistrée"):
            _apply_decision(flow, review)
    if review.draft is not None and review.status in {"awaiting_approval", "approval_required"}:
        with st.expander("Modifier le brouillon"):
            _draft_fields(flow, review.draft)


def render_maintenance() -> None:
    st.title("Maintenance")
    st.caption("Prototype local · Données de maintenance fictives")
    context = local_user_context()
    if context.user_id is None:
        st.error("Une identité locale fournie par le lanceur est requise.")
        return
    view = st.segmented_control(
        "Parcours",
        ["Consultation", "Validation des tickets"],
        default="Validation des tickets" if "workflow" in st.query_params else "Consultation",
        key="maintenance_view",
        required=True,
    )
    if view == "Consultation":
        _consultation(context)
    else:
        try:
            flow = TicketWorkflow(MaintenanceSettings(), context.user_id)
        except ValueError:
            st.error("Configuration locale de la maintenance invalide.")
            return
        _ticket(flow)
