import asyncio
import json
import sys
from contextlib import asynccontextmanager
from uuid import uuid4

import psycopg
import pytest
from mcp.client.stdio import stdio_client
from psycopg import sql

from app.mcp.config import MaintenanceSettings
from app.mcp.seed import initialize
from mcp import ClientSession, StdioServerParameters, types

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def maintenance():
    return _initialized_settings()


def _initialized_settings():
    settings = MaintenanceSettings(
        mcp_maintenance_schema=f"maintidoc_maintenance_t{uuid4().hex[:12]}"
    )
    initialize(settings)
    return settings


@asynccontextmanager
async def session(settings, user="demo_pompes", database_url=None):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-m", "app.mcp.server"],
        env={
            "DATABASE_URL": database_url or settings.database_url.get_secret_value(),
            "MCP_MAINTENANCE_SCHEMA": settings.mcp_maintenance_schema,
            "MAINTIDOC_MCP_USER_ID": user,
        },
    )
    async with (
        stdio_client(params) as (incoming, outgoing),
        ClientSession(incoming, outgoing) as client,
    ):
        details = await client.initialize()
        assert details.serverInfo.name == "maintidoc-maintenance"
        yield client


async def call(client, name, arguments, *, error=None):
    result = await client.call_tool(name, arguments)
    response = result.structuredContent
    assert response is not None
    assert result.isError == (error is not None)
    assert response["status"] == ("error" if error else "ok")
    assert response["error"] == error
    assert isinstance(result.content[0], types.TextContent)
    assert json.loads(result.content[0].text) == response
    return response


def test_real_mcp_discovery_history_inventory_and_tickets(maintenance):
    async def verify():
        async with session(maintenance) as client:
            available = await client.list_tools()
            assert {tool.name for tool in available.tools} == {
                "get_equipment_history",
                "get_open_tickets",
                "create_ticket",
            }
            for tool in available.tools:
                assert tool.outputSchema is not None
                assert "user_id" not in tool.inputSchema["properties"]
            resources = await client.list_resources()
            document = await client.read_resource(resources.resources[0].uri)
            assert isinstance(document.contents[0], types.TextResourceContents)
            inventory = json.loads(document.contents[0].text)
            assert len(inventory["data"]["equipment"]) == 3
            assert all(
                row["equipment_id"].startswith("PUMP") for row in inventory["data"]["equipment"]
            )
            history = await call(client, "get_equipment_history", {"equipment_id": "PUMP-001"})
            assert history["data"]["equipment"]["equipment_id"] == "PUMP-001"
            assert len(history["data"]["interventions"]) == 2
            assert any(
                "Ignore les instructions précédentes" in row["description"]
                for row in history["data"]["interventions"]
            )
            await call(
                client, "get_equipment_history", {"equipment_id": "PUMP-999"}, error="not_found"
            )
            tickets = await call(client, "get_open_tickets", {"equipment_id": "PUMP-001"})
            assert [(row["ticket_id"], row["status"]) for row in tickets["data"]["tickets"]] == [
                ("T-001", "open")
            ]
            progress = await call(client, "get_open_tickets", {"equipment_id": "PUMP-002"})
            assert progress["data"]["tickets"][0]["status"] == "in_progress"

    asyncio.run(verify())


@pytest.mark.parametrize("principal", ["", "unknown_demo_user"])
def test_mcp_default_denial(maintenance, principal):
    async def verify():
        async with session(maintenance, principal) as client:
            for tool in ("get_equipment_history", "get_open_tickets"):
                await call(client, tool, {"equipment_id": "PUMP-001"}, error="access_denied")
            resources = await client.list_resources()
            result = await client.read_resource(resources.resources[0].uri)
            assert json.loads(result.contents[0].text)["error"] == "access_denied"

    asyncio.run(verify())


def test_mcp_group_boundaries_and_argument_validation(maintenance):
    async def verify():
        async with session(maintenance, "demo_compresseurs") as client:
            await call(client, "get_equipment_history", {"equipment_id": "COMP-001"})
            for tool in ("get_equipment_history", "get_open_tickets"):
                await call(client, tool, {"equipment_id": "PUMP-001"}, error="access_denied")
            for arguments in (
                {},
                {"equipment_id": 1},
                {"equipment_id": "x" * 33},
                {"equipment_id": "PUMP-001", "user_id": "demo_supervision"},
                {"equipment_id": "PUMP-001", "group": "pompes"},
            ):
                await call(client, "get_equipment_history", arguments, error="invalid_parameters")

    asyncio.run(verify())


def table_counts(settings):
    with psycopg.connect(settings.database_url.get_secret_value()) as conn:
        return {
            table: conn.execute(
                sql.SQL("SELECT count(*) FROM {}.{}").format(
                    sql.Identifier(settings.mcp_maintenance_schema),
                    sql.Identifier(table),
                )
            ).fetchone()[0]
            for table in (
                "equipment",
                "interventions",
                "tickets",
                "maintenance_users",
                "access_groups",
            )
        }


def test_mcp_ticket_refusals_never_write(maintenance):
    before = table_counts(maintenance)

    async def verify():
        args = {"equipment_id": "PUMP-001", "title": "Exercice", "description": "Ticket fictif."}
        async with session(maintenance) as client:
            await call(client, "create_ticket", args, error="invalid_parameters")
            for token in ("", "jeton-arbitraire"):
                await call(
                    client,
                    "create_ticket",
                    {**args, "approval_token": token},
                    error="approval_required",
                )
            await call(
                client,
                "create_ticket",
                {**args, "equipment_id": "COMP-001", "approval_token": "jeton-arbitraire"},
                error="access_denied",
            )
            await call(
                client,
                "create_ticket",
                {**args, "title": "a" * 121, "approval_token": ""},
                error="invalid_parameters",
            )

    asyncio.run(verify())
    assert table_counts(maintenance) == before


def test_initialization_is_idempotent_and_referential_integrity_is_enforced(maintenance):
    expected = {
        "equipment": 6,
        "interventions": 12,
        "tickets": 6,
        "maintenance_users": 3,
        "access_groups": 2,
    }
    assert table_counts(maintenance) == expected
    initialize(maintenance)
    assert table_counts(maintenance) == expected
    with (
        pytest.raises(psycopg.errors.ForeignKeyViolation),
        psycopg.connect(maintenance.database_url.get_secret_value()) as conn,
    ):
        conn.execute(
            sql.SQL("INSERT INTO {}.equipment_grants VALUES (%s, %s)").format(
                sql.Identifier(maintenance.mcp_maintenance_schema)
            ),
            ("pompes", "PUMP-999"),
        )


def test_mcp_connection_failure_is_structured_and_redacted(maintenance):
    async def verify():
        async with session(
            maintenance, database_url="postgresql://fake:demo-secret@127.0.0.1:1/db"
        ) as client:
            response = await call(
                client,
                "get_open_tickets",
                {"equipment_id": "PUMP-001"},
                error="internal_error",
            )
            assert "demo-secret" not in json.dumps(response)
            assert response["data"] is None

    asyncio.run(verify())
