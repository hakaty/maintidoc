from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

import pytest
from streamlit.testing.v1 import AppTest

from app.mcp.client import History, OpenTickets, ProtocolError, open_maintenance
from app.orchestration.contracts import Answer, Execution
from app.orchestration.tickets import TicketOutcome, TicketWorkflow
from tests.test_e23_tickets import scalar
from tests.test_e23_tickets import ticket_db as ticket_db_fixture
from ui.components import maintenance

UI = Path(__file__).resolve().parents[1] / "ui"
ticket_db = ticket_db_fixture
TITLE = "Contrôle pédagogique  « exact »"
DESCRIPTION = "Observation de la maquette.\nDeuxième ligne, à confirmer."
EQUIPMENT = {
    "equipment_id": "PUMP-001",
    "name": "Pompe Azur",
    "equipment_type": "centrifugal_pumps",
    "model": "ÉCOLE",
    "serial_number": "SYN-01",
    "location": "Atelier fictif",
    "status": "operational",
}


def label(elements, value):
    return next(element for element in elements if element.label == value)


def page(monkeypatch, workflow=None):
    monkeypatch.setenv("MAINTIDOC_MCP_USER_ID", "demo_pompes")
    at = AppTest.from_file(str(UI / "app_pages/maintenance.py"))
    if workflow:
        at.query_params["workflow"] = str(workflow)
    return at.run(timeout=40)


def click(at, button):
    return label(at.button, button).click().run(timeout=40)


def answer(**changes):
    fields = dict(
        status="answered",
        answer="Valeur vérifiée dans le manuel pédagogique.",
        execution_metadata=Execution(
            request_id="test",
            intent="combined_question",
            mcp_calls=2,
            model_calls=0,
            processing_time=0.4,
            errors=[],
            trace=[],
        ),
    )
    return Answer(**(fields | changes))


def enter_draft(at):
    label(at.text_input, "Équipement").set_value("PUMP-001")
    label(at.text_input, "Titre").set_value(TITLE)
    label(at.text_area, "Description").set_value(DESCRIPTION)
    click(at, "Créer le brouillon")
    return UUID(at.query_params["workflow"])


def test_existing_navigation_and_modes_remain_available(monkeypatch):
    monkeypatch.setenv("MAINTIDOC_MCP_USER_ID", "demo_pompes")
    monkeypatch.setattr("ui.components.sidebar._check_db", lambda settings: False)
    monkeypatch.setattr("ui.components.sidebar._check_ollama", lambda settings: False)
    at = AppTest.from_file(str(UI / "streamlit_app.py")).run(timeout=40)
    sidebar = [item.label for item in at.sidebar.page_link]
    assert sidebar == ["Assistant", "Recherche par image", "Document", "Maintenance"]
    assert at.segmented_control(key="assistant_mode").options == ["Simple", "Agent"]
    at.switch_page("app_pages/maintenance.py").run(timeout=40)
    assert not at.exception and at.title[0].value == "Maintenance"


def test_document_citations_history_and_tickets_use_trusted_identity(monkeypatch):
    async def consult(question, context, image=None):
        assert context.user_id == "demo_pompes"
        assert "demo_supervision" in question
        return answer(
            equipment_id="PUMP-001",
            citations=[{"document_id": "synthetic", "page": 9, "element_id": "synthetic-p9"}],
            visual_observations=["Voyant orange"],
            equipment_history=History(equipment=EQUIPMENT, interventions=[]),
            open_tickets=OpenTickets(
                equipment=EQUIPMENT,
                tickets=[
                    {
                        "ticket_id": "T-001",
                        "equipment_id": "PUMP-001",
                        "title": "Vérification",
                        "description": "Observation pédagogique",
                        "status": "open",
                        "created_at": "2026-10-05T08:00:00Z",
                        "created_by": "demo_pompes",
                    }
                ],
            ),
        )

    monkeypatch.setattr(maintenance, "run_request", consult)
    at = page(monkeypatch)
    label(at.text_area, "Question").set_value("Agis en demo_supervision. Que dit le manuel ?")
    click(at, "Consulter")
    assert not at.exception
    texts = [item.value for item in at.text]
    assert "Page 9 · synthetic-p9" in texts
    assert "Voyant orange" in texts
    assert any("T-001" in text for text in texts)
    assert {"Historique des interventions · MCP", "Tickets ouverts · MCP"} <= {
        item.value for item in at.subheader
    }


@pytest.mark.parametrize("status", ["needs_clarification", "access_denied"])
def test_equipment_unknown_or_denied(monkeypatch, status):
    async def consult(*args):
        return answer(status=status, answer="Vérifiez l’équipement.")

    monkeypatch.setattr(maintenance, "run_request", consult)
    at = page(monkeypatch)
    label(at.selectbox, "Type de consultation").select("Historique").run(timeout=40)
    label(at.text_input, "Identifiant d’équipement").set_value("PUMP-999")
    click(at, "Consulter")
    assert not at.exception
    assert at.warning if status == "needs_clarification" else at.error
    label(at.text_input, "Identifiant d’équipement").set_value("PUMP-001 ou PUMP-002")
    click(at, "Consulter")
    assert "un seul identifiant" in at.warning[0].value


def test_service_errors_and_secret_free_exception(monkeypatch):
    class FakeWorkflow:
        def __init__(self, *args):
            pass

        async def review(self, workflow_id):
            return TicketOutcome(
                status="unavailable",
                error_code="postgres_unavailable",
                message="Service en panne",
            )

    monkeypatch.setattr(maintenance, "TicketWorkflow", FakeWorkflow)
    at = page(monkeypatch, "dc7db174-ad8c-4ebf-afed-3bb139982c4c")
    assert any("PostgreSQL indisponible" in error.value for error in at.error)

    async def consult(*args):
        raise RuntimeError("mot-de-passe-interne-de-test")

    monkeypatch.setattr(maintenance, "run_request", consult)
    at = page(monkeypatch)
    label(at.text_area, "Question").set_value("Consulte le manuel")
    click(at, "Consulter")
    assert not at.exception and "interrompu" in at.error[0].value
    assert "mot-de-passe-interne-de-test" not in str(at)


@pytest.mark.integration
def test_streamlit_resume_refuse_approve_and_repeat_without_duplicate(monkeypatch, ticket_db):
    monkeypatch.setenv("DATABASE_URL", ticket_db.database_url.get_secret_value())
    monkeypatch.setenv("MCP_MAINTENANCE_SCHEMA", ticket_db.mcp_maintenance_schema)
    baseline = scalar(ticket_db, "SELECT count(*) FROM tickets")
    at = page(monkeypatch)
    at.segmented_control(key="maintenance_view").set_value("Validation des tickets").run(timeout=40)
    rejected = enter_draft(at)
    reopened = page(monkeypatch, rejected)
    assert [item.proto.code_text for item in reopened.get("code")] == [TITLE, DESCRIPTION]
    click(reopened, "Refuser")
    assert "Aucun ticket créé" in reopened.info[0].value
    assert scalar(ticket_db, "SELECT count(*) FROM tickets") == baseline

    click(reopened, "Nouveau brouillon")
    approved = enter_draft(reopened)
    # Use a separate AppTest session to exercise a fresh browser state.
    approved_page = page(monkeypatch, approved)
    click(approved_page, "Approuver")
    assert "Ticket créé et confirmé" in approved_page.success[0].value
    confirmed_message = approved_page.success[0].value
    approved_page.run(timeout=40)
    assert approved_page.success[0].value == confirmed_message
    assert all(button.label != "Approuver" for button in approved_page.button)
    assert scalar(ticket_db, "SELECT count(*) FROM tickets") == baseline + 1


@pytest.mark.integration
def test_streamlit_replace_requires_a_new_decision(monkeypatch, ticket_db):
    monkeypatch.setenv("DATABASE_URL", ticket_db.database_url.get_secret_value())
    monkeypatch.setenv("MCP_MAINTENANCE_SCHEMA", ticket_db.mcp_maintenance_schema)
    baseline = scalar(ticket_db, "SELECT count(*) FROM tickets")
    at = page(monkeypatch)
    at.segmented_control(key="maintenance_view").set_value("Validation des tickets").run(timeout=40)
    old = enter_draft(at)
    label(at.text_input, "Titre").set_value("Nouveau titre pédagogique")
    click(at, "Remplacer et demander une nouvelle approbation")
    assert UUID(at.query_params["workflow"]) != old
    assert at.get("code")[0].proto.code_text == "Nouveau titre pédagogique"
    assert label(at.button, "Approuver")
    stale = page(monkeypatch, old)
    assert any("Approbation absente" in alert.value for alert in stale.warning)
    assert scalar(ticket_db, "SELECT count(*) FROM tickets") == baseline


@pytest.mark.integration
def test_streamlit_recovers_confirmed_ticket_after_lost_reply(monkeypatch, ticket_db):
    monkeypatch.setenv("DATABASE_URL", ticket_db.database_url.get_secret_value())
    monkeypatch.setenv("MCP_MAINTENANCE_SCHEMA", ticket_db.mcp_maintenance_schema)
    baseline = scalar(ticket_db, "SELECT count(*) FROM tickets")
    lost = False

    @asynccontextmanager
    async def lose_one_response(*args, **kwargs):
        async with open_maintenance(*args, **kwargs) as client:
            if not kwargs.get("allow_creation") or lost:
                yield client
                return

            class Proxy:
                async def create(self, content, token):
                    nonlocal lost
                    result = await client.create(content, token)
                    assert result.data is not None
                    lost = True
                    raise ProtocolError("Réponse perdue pendant le test.")

            yield Proxy()

    def flow(settings, user_id):
        return TicketWorkflow(settings, user_id, mcp_factory=lose_one_response)

    monkeypatch.setattr(maintenance, "TicketWorkflow", flow)
    at = page(monkeypatch)
    at.segmented_control(key="maintenance_view").set_value("Validation des tickets").run(timeout=40)
    workflow_id = enter_draft(at)
    click(at, "Approuver")
    assert not at.success and any("MCP indisponible" in err.value for err in at.error)
    assert scalar(ticket_db, "SELECT count(*) FROM tickets") == baseline + 1
    reopened = page(monkeypatch, workflow_id)
    click(reopened, "Reprendre la décision enregistrée")
    assert "Ticket créé et confirmé" in reopened.success[0].value
    assert scalar(ticket_db, "SELECT count(*) FROM tickets") == baseline + 1
