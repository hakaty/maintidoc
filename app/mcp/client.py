"""SDK client for the trusted local maintenance subprocess."""

import asyncio
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from typing import Annotated, Literal

from mcp.client.stdio import stdio_client
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from app.mcp.config import MaintenanceSettings
from app.mcp.ticket_contract import TicketContent
from app.orchestration.budget import Budget, BudgetExceededError
from mcp import ClientSession, StdioServerParameters

Tool = Literal["get_equipment_history", "get_open_tickets"]
READ_TOOLS = frozenset(("get_equipment_history", "get_open_tickets"))
Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Z][A-Z0-9-]{2,31}$")]
ShortText = Annotated[str, StringConstraints(max_length=240)]
Description = Annotated[str, StringConstraints(max_length=4000)]


class ProtocolError(RuntimeError):
    pass


class Equipment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    equipment_id: Identifier
    name: ShortText
    equipment_type: ShortText
    model: ShortText
    serial_number: ShortText
    location: ShortText
    status: Literal["operational", "maintenance", "retired"]


class Intervention(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intervention_id: ShortText
    equipment_id: Identifier
    intervention_date: date
    intervention_type: ShortText
    description: Description
    technician_id: ShortText
    status: Literal["completed", "cancelled"]


class Ticket(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: ShortText
    equipment_id: Identifier
    title: ShortText
    description: Description
    status: Literal["open", "in_progress"]
    created_at: datetime
    created_by: ShortText


class History(BaseModel):
    model_config = ConfigDict(extra="forbid")
    equipment: Equipment
    interventions: list[Intervention] = Field(max_length=250)


class OpenTickets(BaseModel):
    model_config = ConfigDict(extra="forbid")
    equipment: Equipment
    tickets: list[Ticket] = Field(max_length=250)


class MaintenanceResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["ok", "error"]
    data: History | OpenTickets | None
    error: Literal["access_denied", "not_found", "invalid_parameters", "internal_error"] | None
    message: ShortText


class CreatedTicket(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    ticket_id: Annotated[str, StringConstraints(pattern=r"^T-[0-9a-f]{30}$")]
    equipment_id: Identifier
    status: Literal["open"]
    replayed: bool


class CreationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["ok", "error"]
    data: CreatedTicket | None
    error: Literal[
        "access_denied", "not_found", "invalid_parameters", "internal_error", "approval_required"
    ] | None
    message: ShortText


def validate_result(result, tool: Tool, equipment_id: str) -> MaintenanceResult:
    try:
        payload = MaintenanceResult.model_validate(result.structuredContent)
    except ValidationError:
        raise ProtocolError("Réponse MCP structurée invalide.") from None
    expected = History if tool == "get_equipment_history" else OpenTickets
    if payload.status == "error":
        if not result.isError or payload.data is not None or payload.error is None:
            raise ProtocolError("Réponse d’erreur MCP incohérente.")
        return payload
    if result.isError or payload.error or not isinstance(payload.data, expected):
        raise ProtocolError("Réponse MCP inattendue pour cet outil.")
    data = payload.data
    rows = data.interventions if isinstance(data, History) else data.tickets
    if data.equipment.equipment_id != equipment_id or any(
        row.equipment_id != equipment_id for row in rows
    ):
        raise ProtocolError("Les données MCP concernent un autre équipement.")
    return payload


class MaintenanceClient:
    def __init__(self, session: ClientSession, budget: Budget, *, allow_creation=False) -> None:
        self.session = session
        self.budget = budget
        self.allow_creation = allow_creation

    async def read(self, tool: Tool, equipment_id: str) -> MaintenanceResult:
        if tool not in READ_TOOLS:
            raise ProtocolError("Outil MCP exclu du client de consultation.")
        self.budget.reserve("mcp")
        result = await self.session.call_tool(
            tool,
            {"equipment_id": equipment_id},
            read_timeout_seconds=timedelta(seconds=min(8.0, self.budget.remaining())),
        )
        return validate_result(result, tool, equipment_id)

    async def create(self, content: TicketContent, token: str) -> CreationResult:
        if not self.allow_creation:
            raise ProtocolError("Création exclue du client de consultation.")
        self.budget.reserve("mcp")
        result = await self.session.call_tool(
            "create_ticket", {**content.model_dump(), "approval_token": token},
            read_timeout_seconds=timedelta(seconds=min(8.0, self.budget.remaining())),
        )
        try:
            payload = CreationResult.model_validate(result.structuredContent)
        except ValidationError:
            raise ProtocolError("Réponse de création MCP invalide.") from None
        if payload.status == "error":
            if result.isError and payload.error and payload.data is None:
                return payload
        elif (not result.isError and payload.error is None and payload.data
              and payload.data.equipment_id == content.equipment_id):
            return payload
        raise ProtocolError("Réponse de création MCP incohérente.")


@asynccontextmanager
async def open_maintenance(
    user_id: str,
    budget: Budget,
    settings: MaintenanceSettings | None = None,
    *,
    allow_creation: bool = False,
) -> AsyncIterator[MaintenanceClient]:
    if not user_id:
        raise ProtocolError("Identité locale requise.")
    try:
        config = settings or MaintenanceSettings()
    except ValidationError:
        raise ProtocolError("Configuration MCP invalide.") from None
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-m", "app.mcp.server"],
        env={
            "DATABASE_URL": config.database_url.get_secret_value(),
            "MAINTIDOC_MCP_USER_ID": user_id,
            "MCP_MAINTENANCE_SCHEMA": config.mcp_maintenance_schema,
        },
    )
    # The SDK owns the process. Keep startup/discovery inside a bounded context,
    # then always close the session and the stdio process on exit or cancellation.
    with open(os.devnull, "w", encoding="utf-8") as stderr:
        try:
            async with (
                stdio_client(parameters, errlog=stderr) as (reader, writer),
                ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=8)) as session,
            ):
                async with asyncio.timeout(min(10.0, budget.remaining())):
                    await session.initialize()
                    listed = await session.list_tools()
                    available = {tool.name: tool for tool in listed.tools}
                    expected = {name: {"equipment_id"} for name in READ_TOOLS}
                    if allow_creation:
                        expected["create_ticket"] = {
                            "equipment_id", "title", "description", "approval_token"
                        }
                    if listed.nextCursor or not available.keys() >= expected.keys():
                        raise ProtocolError("Outils MCP de consultation introuvables.")
                    if any(
                        set(available[name].inputSchema.get("required", [])) != fields
                        or set(available[name].inputSchema.get("properties", {}))
                        != fields
                        or not available[name].outputSchema
                        for name, fields in expected.items()
                    ):
                        raise ProtocolError("Contrat d’outil MCP inattendu.")
                yield MaintenanceClient(session, budget, allow_creation=allow_creation)
        except (BudgetExceededError, TimeoutError, ProtocolError):
            raise
        except Exception:
            # SDK task groups wrap subprocess and channel failures. Never
            # surface process diagnostics, database connection strings or inputs.
            raise ProtocolError("Session MCP indisponible.") from None
