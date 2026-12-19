import asyncio
from contextlib import asynccontextmanager
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from pydantic import SecretStr

from app.mcp.client import ProtocolError, open_maintenance
from app.mcp.config import MaintenanceSettings
from app.mcp.seed import initialize
from app.orchestration.budget import Budget
from app.orchestration.tickets import TicketWorkflow, setup_ticket_checkpoints, ticket_checkpointer

USER = "demo_pompes"
TITLE = "Observation de la maquette"
DESCRIPTION = "Voyant observé sur le panneau fictif.\nÀ confirmer sur la maquette."


@pytest.fixture(scope="module")
def ticket_db():
    original = MaintenanceSettings()
    database = f"maintidoc_e23_test_{uuid4().hex[:12]}"
    connection = original.database_url.get_secret_value()
    with psycopg.connect(connection, autocommit=True, connect_timeout=5) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
    settings = MaintenanceSettings(
        database_url=make_conninfo(connection, dbname=database),
        mcp_maintenance_schema="maintidoc_maintenance_e23",
    )
    initialize(settings)
    asyncio.run(setup_ticket_checkpoints(settings))
    return settings


def scalar(settings, query, args=()):
    with psycopg.connect(settings.database_url.get_secret_value()) as conn:
        conn.execute(
            "SELECT set_config('search_path', %s, true)", (settings.mcp_maintenance_schema,)
        )
        return conn.execute(query, args).fetchone()[0]


async def start(settings, *, workflow=None, equipment="PUMP-001"):
    workflow = workflow or TicketWorkflow(settings, USER)
    result = await workflow.start(equipment, TITLE, DESCRIPTION)
    assert result.status == "awaiting_approval"
    assert result.workflow_id is not None
    return result


def test_ambiguous_or_incomplete_request_does_not_open_mcp():
    async def fake(*args, **kwargs):
        raise AssertionError("MCP must not be opened for an ambiguous request")

    flow = TicketWorkflow(MaintenanceSettings(), USER, mcp_factory=fake)
    assert asyncio.run(flow.start("PUMP-001 ou COMP-001", TITLE, DESCRIPTION)).status == (
        "needs_clarification"
    )
    assert asyncio.run(flow.start("PUMP-001", TITLE, "")).status == "needs_clarification"
    assert (
        asyncio.run(flow.start("PUMP-001", "\x1b[2J", DESCRIPTION)).status == "needs_clarification"
    )


@pytest.mark.integration
def test_exact_draft_interrupts_persists_and_human_can_refuse(ticket_db):
    async def scenario():
        before = scalar(ticket_db, "SELECT count(*) FROM tickets")
        created = await start(ticket_db)
        assert created.draft.content.model_dump() == {
            "equipment_id": "PUMP-001",
            "title": TITLE,
            "description": DESCRIPTION,
        }
        assert created.draft.observation == DESCRIPTION
        assert created.draft.document_references == []
        assert created.draft.maintenance_references == ["INT-PUMP-001-2", "INT-PUMP-001-1"]
        assert "TEST-MCP" not in created.model_dump_json()
        async with ticket_checkpointer(ticket_db) as cp:
            checkpoint = await cp.aget_tuple(
                {"configurable": {"thread_id": str(created.workflow_id)}}
            )
            assert checkpoint and checkpoint.checkpoint["channel_values"]["draft"]
            assert any(key == "__interrupt__" for _, key, _ in checkpoint.pending_writes)
        assert scalar(ticket_db, "SELECT count(*) FROM tickets") == before
        reopened = TicketWorkflow(ticket_db, USER)
        reviewed = await reopened.review(created.workflow_id)
        assert reviewed.draft == created.draft
        absent = await reopened.resume(created.workflow_id)
        assert absent.status == "approval_required"
        rejected = await reopened.resume(created.workflow_id, "reject", reviewed.draft)
        assert rejected.status == "rejected" and rejected.ticket is None
        assert (
            await TicketWorkflow(ticket_db, USER).resume(created.workflow_id)
        ).status == "rejected"
        assert scalar(ticket_db, "SELECT count(*) FROM tickets") == before

    asyncio.run(scenario())


@pytest.mark.integration
def test_real_mcp_creation_and_retry_after_a_lost_response(ticket_db):
    @asynccontextmanager
    async def lose_first_reply(*args, **kwargs):
        async with open_maintenance(*args, **kwargs) as client:
            if not kwargs.get("allow_creation"):
                yield client
                return

            class LostReply:
                async def create(self, content, token):
                    result = await client.create(content, token)
                    assert result.status == "ok" and not result.data.replayed
                    raise ProtocolError("Réponse perdue après écriture.")

            yield LostReply()

    async def scenario():
        before = scalar(ticket_db, "SELECT count(*) FROM tickets")
        flow = TicketWorkflow(ticket_db, USER, mcp_factory=lose_first_reply)
        pending = await start(ticket_db, workflow=flow)
        lost = await flow.resume(pending.workflow_id, "approve", pending.draft)
        assert lost.status == "unavailable"
        assert scalar(ticket_db, "SELECT count(*) FROM tickets") == before + 1
        resumed = await TicketWorkflow(ticket_db, USER).resume(pending.workflow_id)
        assert resumed.status == "created" and resumed.ticket.replayed
        assert resumed.mcp_calls_reserved == 3 and resumed.model_calls == 0
        assert scalar(ticket_db, "SELECT count(*) FROM tickets") == before + 1
        assert (await TicketWorkflow(ticket_db, USER).resume(pending.workflow_id)) == resumed
        assert (
            scalar(
                ticket_db,
                "SELECT description FROM tickets WHERE ticket_id = %s",
                (resumed.ticket.ticket_id,),
            )
            == DESCRIPTION
        )
        assert (
            scalar(
                ticket_db,
                "SELECT write_attempts FROM ticket_workflows WHERE workflow_id = %s",
                (pending.workflow_id,),
            )
            == 2
        )

    asyncio.run(scenario())


@pytest.mark.integration
def test_identity_and_equipment_group_are_checked_before_approval(ticket_db):
    async def scenario():
        pending = await start(ticket_db)
        attacker = TicketWorkflow(ticket_db, "demo_compresseurs")
        assert (await attacker.review(pending.workflow_id)).status == "access_denied"
        assert (await attacker.resume(pending.workflow_id, "approve", pending.draft)).status == (
            "access_denied"
        )
        other = await TicketWorkflow(ticket_db, USER).start("COMP-001", TITLE, DESCRIPTION)
        assert other.status == "access_denied"
        assert (
            scalar(
                ticket_db,
                "SELECT decision FROM ticket_workflows WHERE workflow_id = %s",
                (pending.workflow_id,),
            )
            is None
        )

    asyncio.run(scenario())


@pytest.mark.integration
def test_tokens_require_exact_content_and_owner_and_expire(ticket_db):
    async def scenario():
        before = scalar(ticket_db, "SELECT count(*) FROM tickets")
        draft = (await start(ticket_db)).draft
        repository = TicketWorkflow(ticket_db, USER).repository
        repository.record_decision(USER, draft.workflow_id, draft.content, "approve")
        token = repository.reserve_write(USER, draft.workflow_id, draft.content)
        async with open_maintenance(USER, Budget(), ticket_db, allow_creation=True) as client:
            arbitrary = await client.create(draft.content, "faux_jeton")
            assert arbitrary.error == "approval_required"
        for changes in (
            {"title": TITLE + " "},
            {"description": DESCRIPTION + " "},
            {"equipment_id": "PUMP-002"},
        ):
            async with open_maintenance(USER, Budget(), ticket_db, allow_creation=True) as client:
                result = await client.create(draft.content.model_copy(update=changes), token)
                assert result.error == "approval_required"
        async with open_maintenance(
            "demo_supervision",
            Budget(),
            ticket_db,
            allow_creation=True,
        ) as client:
            assert (await client.create(draft.content, token)).error == "approval_required"
        with psycopg.connect(ticket_db.database_url.get_secret_value()) as conn:
            conn.execute(
                sql.SQL(
                    "UPDATE {}.ticket_workflows SET approval_expires_at = clock_timestamp() "
                    "- interval '1 second' WHERE workflow_id = %s"
                ).format(sql.Identifier(ticket_db.mcp_maintenance_schema)),
                (draft.workflow_id,),
            )
        async with open_maintenance(USER, Budget(), ticket_db, allow_creation=True) as client:
            assert (await client.create(draft.content, token)).error == "approval_required"
        assert (await TicketWorkflow(ticket_db, USER).resume(draft.workflow_id)).status == (
            "approval_required"
        )
        assert scalar(ticket_db, "SELECT count(*) FROM tickets") == before

    asyncio.run(scenario())


@pytest.mark.integration
def test_replacing_an_approved_draft_revokes_it_and_pauses_again(ticket_db):
    async def scenario():
        flow = TicketWorkflow(ticket_db, USER)
        original = (await start(ticket_db)).draft
        flow.repository.record_decision(USER, original.workflow_id, original.content, "approve")
        token = flow.repository.reserve_write(USER, original.workflow_id, original.content)
        replacement = await flow.replace(original.workflow_id, "PUMP-002", TITLE, DESCRIPTION)
        assert replacement.status == "awaiting_approval"
        assert replacement.draft.workflow_id != original.workflow_id
        assert replacement.draft.content.equipment_id == "PUMP-002"
        assert (await flow.resume(original.workflow_id)).status == "approval_required"
        assert (await flow.resume(replacement.workflow_id)).status == "approval_required"
        async with open_maintenance(USER, Budget(), ticket_db, allow_creation=True) as client:
            assert (await client.create(original.content, token)).error == "approval_required"
        assert (
            scalar(
                ticket_db,
                "SELECT decision FROM ticket_workflows WHERE workflow_id = %s",
                (original.workflow_id,),
            )
            == "approve"
        )

    asyncio.run(scenario())


@pytest.mark.integration
def test_concurrent_mcp_calls_share_one_ticket(ticket_db):
    async def scenario():
        before = scalar(ticket_db, "SELECT count(*) FROM tickets")
        draft = (await start(ticket_db)).draft
        repository = TicketWorkflow(ticket_db, USER).repository
        repository.record_decision(USER, draft.workflow_id, draft.content, "approve")
        token = repository.reserve_write(USER, draft.workflow_id, draft.content)

        async def invoke():
            async with open_maintenance(USER, Budget(), ticket_db, allow_creation=True) as client:
                return await client.create(draft.content, token)

        first, second = await asyncio.gather(invoke(), invoke())
        assert first.status == second.status == "ok"
        assert first.data.ticket_id == second.data.ticket_id
        assert {first.data.replayed, second.data.replayed} == {True, False}
        assert (await invoke()).data.replayed
        assert scalar(ticket_db, "SELECT count(*) FROM tickets") == before + 1

    asyncio.run(scenario())


@pytest.mark.integration
def test_write_budget_survives_retries_and_mcp_unavailable(ticket_db):
    calls = []

    @asynccontextmanager
    async def fail_writes(*args, **kwargs):
        if kwargs.get("allow_creation"):
            calls.append("write")
            raise ProtocolError("Serveur indisponible.")
        async with open_maintenance(*args, **kwargs) as client:
            yield client

    async def scenario():
        before = scalar(ticket_db, "SELECT count(*) FROM tickets")
        flow = TicketWorkflow(ticket_db, USER, mcp_factory=fail_writes)
        draft = (await start(ticket_db, workflow=flow)).draft
        assert (await flow.resume(draft.workflow_id, "approve", draft)).status == "unavailable"
        assert (await flow.resume(draft.workflow_id)).status == "unavailable"
        assert (await flow.resume(draft.workflow_id)).status == "budget_exceeded"
        assert len(calls) == 2 and scalar(ticket_db, "SELECT count(*) FROM tickets") == before

    asyncio.run(scenario())


def test_postgres_connection_failure_returns_structured_error():
    settings = MaintenanceSettings(database_url=SecretStr("postgresql://127.0.0.1:1/e23"))
    result = asyncio.run(TicketWorkflow(settings, USER).start("PUMP-001", TITLE, DESCRIPTION))
    assert result.status == "unavailable" and result.ticket is None
