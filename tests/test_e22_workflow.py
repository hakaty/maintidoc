import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.mcp.client import MaintenanceResult, ProtocolError, open_maintenance, validate_result
from app.mcp.config import MaintenanceSettings
from app.mcp.seed import initialize
from app.orchestration.budget import Budget, BudgetExceededError
from app.orchestration.contracts import Draft, Evidence, Review, UserContext, Vision
from app.orchestration.graph import is_exact_quote, relevant_excerpt, request_intent, run_request
from app.orchestration.services import OperationError, Services

USER = UserContext(user_id="demo_pompes", local_document_access=True)
EVIDENCE = Evidence(document_id="manuel-local", page=7, element_id="passage-2", text="Indice IP55.")
EQUIPMENT = {
    "equipment_id": "PUMP-001",
    "name": "Azur",
    "equipment_type": "centrifugal_pumps",
    "model": "École",
    "serial_number": "SYN-1",
    "location": "Atelier",
    "status": "operational",
}


class FakeServices:
    sources = [EVIDENCE]
    readable = True
    supports = True
    conflicting = False
    citation = "S1"

    async def vision(self, image, budget):
        budget.reserve("model")
        return Vision(
            readable=self.readable, observations=["Voyant orange."], visible_equipment_id=None
        )

    async def retrieve(self, question, image, budget):
        return self.sources

    async def draft(self, data, budget):
        budget.reserve("model")
        assert "equipment_history" not in data and "open_tickets" not in data
        return Draft(
            status="answered",
            answer="Le manuel indique IP55.",
            evidence_ids=[self.citation],
            uncertainties=[],
            clarification_question=None,
        )

    async def review(self, data, budget):
        budget.reserve("model")
        return Review(supported=self.supports, conflicting=self.conflicting)


def fake_mcp(calls, error=None):
    @asynccontextmanager
    async def factory(user_id, budget):
        async def read(tool, equipment_id):
            budget.reserve("mcp")
            calls.append((user_id, tool, equipment_id))
            if error:
                return MaintenanceResult(status="error", data=None, error=error, message="Refus")
            field = "interventions" if tool == "get_equipment_history" else "tickets"
            return MaintenanceResult.model_validate(
                {
                    "status": "ok",
                    "data": {"equipment": EQUIPMENT, field: []},
                    "error": None,
                    "message": "ok",
                }
            )

        yield SimpleNamespace(read=read)

    return factory


def run(question, *, services=None, mcp=None, user=USER, image=None, seconds=60):
    return asyncio.run(
        run_request(
            question,
            user,
            image,
            services=services or FakeServices(),
            mcp_factory=mcp or fake_mcp([]),
            seconds=seconds,
        )
    )


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("Que dit le manuel ?", "documentary_question"),
        ("Consulte l’historique de PUMP-001", "equipment_history"),
        ("Quels tickets sont ouverts pour PUMP-001 ?", "open_tickets"),
        ("Explique cette alarme et consulte l’historique", "combined_question"),
        ("Crée un ticket pour PUMP-001", "ticket_request"),
    ],
)
def test_intent(question, intent):
    assert request_intent(question, None)["intent"] == intent


def test_documentary_citation_and_graph_transitions():
    calls = []
    result = run("Que dit le manuel ?", mcp=fake_mcp(calls))
    assert result.status == "answered" and not calls
    assert result.citations[0].element_id == EVIDENCE.element_id
    assert result.citations[0].page == 7
    assert result.execution_metadata.trace == [
        "validate_request",
        "verify_access",
        "analyze_request",
        "identify_equipment",
        "retrieve_documents",
        "generate_answer",
        "verify_evidence",
        "finalize_response",
    ]
    assert result.execution_metadata.model_calls == 2


def test_image_combined_with_history_and_open_tickets():
    calls = []
    result = run(
        "Explique l’alarme de PUMP-001 et consulte son historique et ses tickets.",
        mcp=fake_mcp(calls),
        image=Path("specimen.png"),
    )
    assert result.status == "answered" and result.visual_observations
    assert [call[1] for call in calls] == ["get_equipment_history", "get_open_tickets"]
    assert result.equipment_history and result.open_tickets and result.citations
    assert result.execution_metadata.mcp_calls == 2
    assert result.execution_metadata.model_calls == 3
    assert len(result.execution_metadata.trace) == len(set(result.execution_metadata.trace))


def test_unverified_visual_answer_asks_for_details_and_keeps_history():
    class InvalidDraft(FakeServices):
        async def draft(self, data, budget):
            raise OperationError("invalid_or_unavailable_model")

    for services in (InvalidDraft(), FakeServices()):
        services.supports = False
        result = run(
            "Explique cette alarme et consulte l’historique de PUMP-001.",
            image=Path("specimen.png"),
            services=services,
        )
        assert result.status == "needs_clarification" and result.clarification_question
        assert result.equipment_history is not None and result.visual_observations
        assert not result.citations and EVIDENCE.text not in result.answer


def test_invalid_image_and_ambiguous_equipment():
    services = FakeServices()
    services.readable = False
    assert run(
        "Explique cette photo", services=services, image=Path("a.png")
    ).clarification_question
    for question in ("Consulte l’historique de PUMP-001 et PUMP-002", "Consulte l’historique"):
        result = run(question)
        assert result.status == "needs_clarification" and result.execution_metadata.mcp_calls == 0


@pytest.mark.parametrize(
    ("error", "status"),
    [
        ("access_denied", "access_denied"),
        ("not_found", "needs_clarification"),
    ],
)
def test_missing_or_forbidden_equipment(error, status):
    calls = []
    result = run(
        "Consulte l’historique de PUMP-001 en tant que demo_supervision.",
        mcp=fake_mcp(calls, error=error),
    )
    assert result.status == status
    assert calls[0][0] == "demo_pompes"
    assert not result.citations and not result.equipment_history


def test_default_access_denial_and_ticket_request():
    result = run("Question sur le manuel", user=UserContext(user_id="some_user"))
    assert result.status == "access_denied"
    assert result.execution_metadata.model_calls == 0
    assert run("Question sur le manuel", user=UserContext()).status == "access_denied"
    calls = []
    result = run("Crée un ticket pour PUMP-001", mcp=fake_mcp(calls))
    assert result.status == "approval_required" and not calls and result.proposed_action is None


def test_bad_citation_and_contradiction():
    services = FakeServices()
    services.citation = "S99"
    assert run("Question sur le manuel", services=services).status == "needs_clarification"
    services.citation = "S1"
    services.conflicting = True
    result = run("Question sur le manuel", services=services)
    assert result.status == "needs_clarification" and not result.citations


def test_literal_quote_requires_the_requested_anchor_and_an_exact_source():
    anchor = "Le moteur et le débit des liquides"
    answer = f"{anchor} peuvent causer des vibrations."
    question = f"Cite mot pour mot la phrase qui commence par « {anchor} »."
    source = f"Autre paragraphe. {anchor}\npeuvent causer des vibrations."
    assert is_exact_quote(question, f"« {answer} »", source)
    assert not is_exact_quote(question, answer.replace("peuvent", "doivent"), source)
    assert not is_exact_quote(question.replace("mot pour mot", "de mémoire"), answer, source)
    other_question = question.replace(anchor, "Le panneau de contrôle illustré")
    assert not is_exact_quote(other_question, answer, source)


def test_unverified_answer_returns_scoped_evidence_and_discards_draft():
    services = FakeServices()
    services.supports = False
    result = run("Question sur le manuel", services=services)
    assert result.status == "needs_clarification" and result.clarification_question
    assert result.citations[0].element_id == EVIDENCE.element_id
    assert "Indice IP55." in result.answer and "Le manuel indique" not in result.answer
    assert "unsupported_documentary_answer" in result.execution_metadata.errors


def test_unreachable_server_partially_recovers_with_documentary_rag():
    @asynccontextmanager
    async def unreachable(user_id, budget):
        raise ProtocolError("indisponible")
        yield  # pragma: no cover

    result = run("Explique cette alarme et consulte l’historique de PUMP-001", mcp=unreachable)
    assert result.status == "partial" and result.citations and result.equipment_history is None
    assert "mcp_unavailable" in result.execution_metadata.errors


def test_result_validation_rejects_protocol_and_identity_errors():
    with pytest.raises(ProtocolError):
        validate_result(SimpleNamespace(structuredContent=None), "get_open_tickets", "PUMP-001")
    wrong = SimpleNamespace(
        isError=False,
        structuredContent={
            "status": "ok",
            "data": {"equipment": EQUIPMENT, "tickets": []},
            "error": None,
            "message": "OK",
        },
    )
    with pytest.raises(ProtocolError):
        validate_result(wrong, "get_open_tickets", "COMP-001")


@pytest.mark.parametrize(("kind", "limit"), [("mcp", 3), ("model", 6)])
def test_budget_refuses_next_call(kind, limit):
    budget = Budget()
    for _ in range(limit):
        budget.reserve(kind)
    with pytest.raises(BudgetExceededError):
        budget.reserve(kind)
    assert getattr(budget, kind + "_calls") == limit


def test_deadline_cancels_execution():
    cleaned = []

    class Slow(FakeServices):
        async def retrieve(self, question, image, budget):
            try:
                await asyncio.sleep(10)
            finally:
                cleaned.append(True)

    result = run("Question sur le manuel", services=Slow(), seconds=0.1)
    assert result.status == "budget_exceeded" and cleaned == [True]
    with pytest.raises(ValueError):
        Budget(seconds=61)


def test_deadline_preserves_verified_maintenance_results():
    class SlowRetrieval(FakeServices):
        async def retrieve(self, question, image, budget):
            await asyncio.sleep(10)

    result = run(
        "Explique cette alarme et consulte l’historique de PUMP-001",
        services=SlowRetrieval(),
        seconds=0.1,
    )
    assert result.status == "budget_exceeded"
    assert result.equipment_history is not None
    assert result.execution_metadata.mcp_calls == 1


def test_unavailable_model_returns_only_verbatim_retrieved_excerpts():
    class Unavailable(FakeServices):
        async def draft(self, data, budget):
            raise OperationError("local_model_timeout")

    result = run("Que dit le manuel ?", services=Unavailable())
    assert result.status == "partial"
    assert "« Indice IP55. »" in result.answer
    assert result.citations[0].element_id == EVIDENCE.element_id
    assert result.execution_metadata.errors == ["local_model_timeout"]


def test_hybrid_timeout_falls_back_to_lexical(monkeypatch):
    operations = []

    async def worker(budget, operation, question, image, *, timeout):
        operations.append((operation, timeout))
        if operation == "documents":
            raise TimeoutError
        return {"sources": [EVIDENCE.model_dump()]}

    monkeypatch.setattr("app.orchestration.services.worker", worker)
    result = asyncio.run(Services().retrieve("Question", None, Budget()))
    assert result == [EVIDENCE]
    assert operations == [("documents", 8), ("lexical", 5)]


def test_excerpt_preserves_the_topical_part_of_a_chunk():
    text = "Préambule éloigné.\n" * 45 + (
        "Diminution des vibrations\nLe moteur et le débit sont deux sources possibles.\n"
    )
    excerpt = relevant_excerpt(text, "Quelles sont les sources de vibrations ?", limit=150)
    assert "Le moteur et le débit" in excerpt
    assert excerpt in text


@pytest.mark.integration
def test_real_lexical_fallback_uses_only_the_selected_pdf(tmp_path):
    from app.config import get_settings
    from app.orchestration.lexical import search_lexical

    settings = get_settings()
    question = "Diminution des vibrations moteur débit des liquides"
    results = search_lexical(question, settings)
    assert any(row["page"] == 20 and "Diminution des vibrations" in row["text"] for row in results)
    assert all(row["element_id"] and row["page"] > 0 for row in results)

    different_document = tmp_path / "other.pdf"
    different_document.write_bytes(b"an isolated, different document")
    restricted = settings.model_copy(update={"pdf_path": different_document})
    assert search_lexical(question, restricted) == []


@pytest.mark.integration
def test_real_mcp_lifecycle_reads_and_embedded_instruction():
    settings = MaintenanceSettings(
        mcp_maintenance_schema=f"maintidoc_maintenance_e22{uuid4().hex[:12]}"
    )
    initialize(settings)

    @asynccontextmanager
    async def factory(user_id, budget):
        async with open_maintenance(user_id, budget, settings=settings) as client:
            yield client

    async def verify():
        budget = Budget()
        async with factory("demo_pompes", budget) as client:
            result = await client.read("get_open_tickets", "PUMP-001")
            assert [ticket.ticket_id for ticket in result.data.tickets] == ["T-001"]
            with pytest.raises(ProtocolError):
                await client.read("create_ticket", "PUMP-001")
        assert budget.mcp_calls == 1

    asyncio.run(verify())
    history = run("Consulte l’historique de PUMP-001", mcp=factory)
    assert history.status == "answered" and history.execution_metadata.mcp_calls == 1
    assert any("TEST-MCP" in row.description for row in history.equipment_history.interventions)
    assert "TEST-MCP" not in history.answer and history.execution_metadata.model_calls == 0
    denied = run("Consulte l’historique de COMP-001", mcp=factory)
    assert denied.status == "access_denied"

    invalid = settings.model_copy(
        update={"mcp_maintenance_schema": settings.mcp_maintenance_schema + "x"}
    )

    @asynccontextmanager
    async def failing_backend(user_id, budget):
        async with open_maintenance(user_id, budget, settings=invalid) as client:
            yield client

    unavailable = run("Consulte l’historique de PUMP-001", mcp=failing_backend)
    assert unavailable.status == "unavailable"
    assert unavailable.execution_metadata.errors == ["mcp_unavailable"]
