"""Durable human branch for the explicit maintenance workflow."""

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Literal, TypedDict
from uuid import UUID, uuid4

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from langsmith import tracing_context
from psycopg.rows import dict_row
from pydantic import BaseModel, Field, ValidationError

from app.mcp.client import CreatedTicket, History, ProtocolError, open_maintenance
from app.mcp.config import MaintenanceSettings
from app.mcp.repository import (
    AccessDeniedError,
    ApprovalRequiredError,
    EquipmentNotFoundError,
    MaintenanceRepository,
    TicketAttemptsExhaustedError,
)
from app.mcp.ticket_contract import TicketContent
from app.orchestration.budget import Budget, BudgetExceededError
from app.orchestration.graph import equipment_candidates

Decision = Literal["approve", "reject"]
PHASE_SECONDS = 18


class TicketDraft(BaseModel):
    workflow_id: UUID
    content: TicketContent
    equipment_name: str
    status: Literal["draft"] = "draft"
    observation: str
    document_references: list[str] = Field(default_factory=list)
    maintenance_references: list[str] = Field(default_factory=list)
    uncertainties: list[str]


class TicketOutcome(BaseModel):
    status: Literal[
        "needs_clarification",
        "awaiting_approval",
        "rejected",
        "approval_required",
        "access_denied",
        "unavailable",
        "busy",
        "budget_exceeded",
        "created",
    ]
    workflow_id: UUID | None = None
    message: str
    error_code: Literal["postgres_unavailable", "mcp_unavailable"] | None = None
    draft: TicketDraft | None = None
    ticket: CreatedTicket | None = None
    decision: Decision | None = None
    mcp_calls_reserved: int = 0
    model_calls: int = 0


class TicketState(TypedDict, total=False):
    workflow_id: str
    content: dict
    draft: dict
    decision: Decision
    outcome: dict


class WorkflowBusyError(Exception):
    pass


class ThreadedPostgresSaver(PostgresSaver):
    """Run psycopg in worker threads while Windows MCP uses a Proactor loop."""

    async def aget_tuple(self, config):
        return await asyncio.to_thread(self.get_tuple, config)

    async def aput(self, config, checkpoint, metadata, new_versions):
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(self, config, writes, task_id, task_path=""):
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)


@asynccontextmanager
async def ticket_checkpointer(settings: MaintenanceSettings, workflow_id: UUID | None = None):
    conn = await asyncio.to_thread(
        psycopg.connect,
        settings.database_url.get_secret_value(),
        autocommit=True,
        row_factory=dict_row,
        connect_timeout=4,
        options=f"-c search_path={settings.mcp_maintenance_schema},pg_catalog "
        "-c statement_timeout=4000 -c lock_timeout=3500",
    )
    try:
        if workflow_id is not None:
            # A separate lock from the MCP transaction's short row locks. The
            # connection close releases it even if the launcher stops abruptly.
            cursor = await asyncio.to_thread(
                conn.execute,
                "SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS acquired",
                (f"{settings.mcp_maintenance_schema}:ticket:{workflow_id}",),
            )
            if not (await asyncio.to_thread(cursor.fetchone))["acquired"]:
                raise WorkflowBusyError
        yield ThreadedPostgresSaver(conn, serde=JsonPlusSerializer(allowed_msgpack_modules=[]))
    finally:
        await asyncio.to_thread(conn.close)


async def setup_ticket_checkpoints(settings: MaintenanceSettings) -> None:
    async with ticket_checkpointer(settings) as checkpointer:
        await asyncio.to_thread(checkpointer.setup)


def build_ticket_graph(
    checkpointer,
    repository: MaintenanceRepository,
    user_id: str,
    budget: Budget,
    mcp_factory: Callable = open_maintenance,
):
    graph = StateGraph(TicketState)

    async def prepare(state: TicketState) -> TicketState:
        workflow_id = UUID(state["workflow_id"])
        content = TicketContent.model_validate(state["content"])
        async with mcp_factory(user_id, budget, repository.settings) as client:
            result = await client.read("get_equipment_history", content.equipment_id)
        if result.error in {"access_denied", "not_found"}:
            outcome = TicketOutcome(
                status=(
                    "access_denied" if result.error == "access_denied" else "needs_clarification"
                ),
                message="Vérifiez l’identifiant et vos droits sur cet équipement.",
                mcp_calls_reserved=budget.mcp_calls,
            )
            return {"outcome": outcome.model_dump(mode="json")}
        if not isinstance(result.data, History):
            raise ProtocolError("Historique MCP indisponible.")
        draft = TicketDraft(
            workflow_id=workflow_id,
            content=content,
            equipment_name=result.data.equipment.name,
            observation=content.description,
            maintenance_references=[row.intervention_id for row in result.data.interventions],
            uncertainties=["La description fournie est une observation. Diagnostic non établi."],
        )
        await asyncio.to_thread(repository.register_draft, user_id, workflow_id, content)
        return {"draft": draft.model_dump(mode="json")}

    def human_review(state: TicketState) -> TicketState:
        # Pure node. LangGraph runs it again on resume before returning the decision.
        return {"decision": interrupt(state["draft"])}

    async def create(state: TicketState) -> TicketState:
        draft = TicketDraft.model_validate(state["draft"])
        if state["decision"] == "reject":
            outcome = TicketOutcome(
                status="rejected",
                workflow_id=draft.workflow_id,
                decision="reject",
                message="Brouillon refusé. Aucun ticket créé.",
                mcp_calls_reserved=1,
            )
            return {"outcome": outcome.model_dump(mode="json")}

        row = await asyncio.to_thread(repository.workflow, user_id, draft.workflow_id)
        if row["decision"] != "approve" or not row["valid"] or state["decision"] != "approve":
            raise ApprovalRequiredError
        reserved = 1 + row["write_attempts"]
        if row["ticket_id"] and row["write_attempts"] == 2:
            # A second reply can also be lost. PostgreSQL's transactional receipt
            # proves the MCP write without spending a fourth call.
            ticket = CreatedTicket(
                ticket_id=row["ticket_id"],
                equipment_id=draft.content.equipment_id,
                status="open",
                replayed=True,
            )
        else:
            token = await asyncio.to_thread(
                repository.reserve_write,
                user_id,
                draft.workflow_id,
                draft.content,
            )
            budget.mcp_calls = reserved
            async with mcp_factory(
                user_id, budget, repository.settings, allow_creation=True
            ) as client:
                result = await client.create(draft.content, token)
            if result.error in {"access_denied", "not_found"}:
                raise AccessDeniedError
            if result.error == "approval_required":
                raise ApprovalRequiredError
            if result.data is None:
                raise ProtocolError("Écriture MCP indisponible.")
            ticket = result.data
            reserved += 1
        outcome = TicketOutcome(
            status="created",
            workflow_id=draft.workflow_id,
            decision="approve",
            message="Création confirmée par le service de maintenance.",
            ticket=ticket,
            mcp_calls_reserved=reserved,
        )
        return {"outcome": outcome.model_dump(mode="json")}

    graph.add_node("prepare_ticket_draft", prepare)
    graph.add_node("human_review", human_review)
    graph.add_node("confirm_ticket", create)
    graph.add_edge(START, "prepare_ticket_draft")
    graph.add_conditional_edges(
        "prepare_ticket_draft",
        lambda state: END if state.get("outcome") else "human_review",
        [END, "human_review"],
    )
    graph.add_edge("human_review", "confirm_ticket")
    graph.add_edge("confirm_ticket", END)
    return graph.compile(checkpointer=checkpointer)


class TicketWorkflow:
    def __init__(
        self,
        settings: MaintenanceSettings,
        user_id: str,
        *,
        mcp_factory=open_maintenance,
    ):
        self.settings = settings
        self.user_id = user_id
        self.repository = MaintenanceRepository(settings)
        self.mcp_factory = mcp_factory

    @asynccontextmanager
    async def _graph(self, workflow_id: UUID):
        budget = Budget(PHASE_SECONDS)
        async with (
            asyncio.timeout(budget.remaining()),
            ticket_checkpointer(self.settings, workflow_id) as checkpointer,
        ):
            with tracing_context(enabled=False):
                yield (
                    build_ticket_graph(
                        checkpointer,
                        self.repository,
                        self.user_id,
                        budget,
                        self.mcp_factory,
                    ),
                    {"configurable": {"thread_id": str(workflow_id)}},
                )

    @staticmethod
    def _outcome(
        values: dict,
        workflow_id: UUID,
        reserved: int = 1,
        decision: Decision | None = None,
    ) -> TicketOutcome:
        if values.get("outcome"):
            return TicketOutcome.model_validate(values["outcome"])
        if "draft" not in values:
            raise ProtocolError("Brouillon durable indisponible.")
        return TicketOutcome(
            status="awaiting_approval",
            workflow_id=workflow_id,
            message=(
                "Décision enregistrée. La reprise est disponible."
                if decision
                else "Brouillon enregistré. Une décision humaine est requise."
            ),
            decision=decision,
            draft=TicketDraft.model_validate(values["draft"]),
            mcp_calls_reserved=reserved,
        )

    @staticmethod
    def _failure(exc: Exception, workflow_id: UUID | None = None) -> TicketOutcome:
        error_code = None
        if isinstance(exc, (AccessDeniedError, EquipmentNotFoundError)):
            status, message = "access_denied", "Accès au workflow ou à l’équipement refusé."
        elif isinstance(exc, ApprovalRequiredError):
            status, message = "approval_required", "Approbation absente, expirée ou non conforme."
        elif isinstance(exc, WorkflowBusyError):
            status, message = "busy", "Ce workflow est déjà en cours de traitement."
        elif isinstance(exc, (TimeoutError, BudgetExceededError, TicketAttemptsExhaustedError)):
            status, message = "budget_exceeded", "Budget automatique de traitement atteint."
        else:
            status, message = "unavailable", "Le service de maintenance est indisponible."
            if isinstance(exc, psycopg.Error):
                error_code = "postgres_unavailable"
            elif isinstance(exc, ProtocolError):
                error_code = "mcp_unavailable"
        return TicketOutcome(
            status=status,
            workflow_id=workflow_id,
            message=message,
            error_code=error_code,
        )

    async def start(self, equipment: str, title: str, observation: str) -> TicketOutcome:
        return await self._start(equipment, title, observation)

    async def replace(
        self,
        workflow_id: UUID,
        equipment: str,
        title: str,
        observation: str,
    ) -> TicketOutcome:
        return await self._start(equipment, title, observation, previous=workflow_id)

    async def _start(
        self,
        equipment: str,
        title: str,
        observation: str,
        *,
        previous: UUID | None = None,
    ) -> TicketOutcome:
        candidates = equipment_candidates(equipment) if len(equipment) <= 100 else set()
        if len(candidates) != 1:
            return TicketOutcome(
                status="needs_clarification",
                message="Indiquez un seul identifiant d’équipement.",
            )
        try:
            content = TicketContent(
                equipment_id=next(iter(candidates)),
                title=title,
                description=observation,
            )
        except ValidationError:
            return TicketOutcome(
                status="needs_clarification",
                message="Précisez le titre et l’observation à consigner.",
            )
        workflow_id = uuid4()
        try:
            if previous is not None:
                async with self._graph(previous):
                    await asyncio.to_thread(self.repository.revoke_draft, self.user_id, previous)
            async with self._graph(workflow_id) as (graph, config):
                values = await graph.ainvoke(
                    {"workflow_id": str(workflow_id), "content": content.model_dump()},
                    config,
                    durability="sync",
                )
                return self._outcome(values, workflow_id)
        except (
            AccessDeniedError,
            EquipmentNotFoundError,
            ApprovalRequiredError,
            psycopg.Error,
            ProtocolError,
            TimeoutError,
            BudgetExceededError,
            WorkflowBusyError,
        ) as exc:
            return self._failure(exc, workflow_id)

    async def review(self, workflow_id: UUID) -> TicketOutcome:
        return await self._resume(workflow_id, review_only=True)

    async def resume(
        self,
        workflow_id: UUID,
        decision: Decision | None = None,
        draft: TicketDraft | None = None,
    ) -> TicketOutcome:
        return await self._resume(workflow_id, decision=decision, draft=draft)

    async def _resume(
        self,
        workflow_id: UUID,
        *,
        review_only=False,
        decision: Decision | None = None,
        draft: TicketDraft | None = None,
    ) -> TicketOutcome:
        try:
            async with self._graph(workflow_id) as (graph, config):
                row = await asyncio.to_thread(self.repository.workflow, self.user_id, workflow_id)
                if row["revoked_at"] is not None:
                    raise ApprovalRequiredError
                snapshot = await graph.aget_state(config)
                if (
                    review_only
                    and not snapshot.values.get("outcome")
                    and row["decision"] == "approve"
                    and not row["valid"]
                ):
                    return TicketOutcome(
                        status="approval_required",
                        workflow_id=workflow_id,
                        message="L’approbation a expiré. Préparez un nouveau brouillon.",
                        draft=TicketDraft.model_validate(snapshot.values["draft"]),
                    )
                if review_only or snapshot.values.get("outcome"):
                    return self._outcome(
                        snapshot.values,
                        workflow_id,
                        1 + row["write_attempts"],
                        row["decision"],
                    )
                if decision is not None:
                    if draft is None or draft.workflow_id != workflow_id:
                        raise ApprovalRequiredError
                    await asyncio.to_thread(
                        self.repository.record_decision,
                        self.user_id,
                        workflow_id,
                        draft.content,
                        decision,
                    )
                else:
                    decision = row["decision"]
                if decision is None:
                    raise ApprovalRequiredError
                values = await graph.ainvoke(
                    Command(resume=decision) if snapshot.interrupts else None,
                    config,
                    durability="sync",
                )
                return self._outcome(values, workflow_id)
        except (
            AccessDeniedError,
            EquipmentNotFoundError,
            ApprovalRequiredError,
            TicketAttemptsExhaustedError,
            psycopg.Error,
            ProtocolError,
            TimeoutError,
            BudgetExceededError,
            WorkflowBusyError,
        ) as exc:
            return self._failure(exc, workflow_id)
