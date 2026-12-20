"""Typed input, evidence and output contracts for the local graph."""

import os
from pathlib import Path
from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from app.mcp.client import History, OpenTickets

Intent = Literal[
    "documentary_question",
    "image_question",
    "equipment_history",
    "open_tickets",
    "combined_question",
    "ticket_request",
    "clarification_required",
    "unsupported_request",
]


class UserContext(BaseModel):
    """Set by the application launcher, never derived from a request or model."""

    model_config = ConfigDict(frozen=True)
    user_id: str | None = None
    local_document_access: bool = False


def local_user_context() -> UserContext:
    return UserContext(
        user_id=os.getenv("MAINTIDOC_MCP_USER_ID", "").strip() or None,
        local_document_access=os.getenv("MAINTIDOC_LOCAL_DOCUMENT_ACCESS") == "1",
    )


class Citation(BaseModel):
    document_id: str
    page: int = Field(gt=0)
    element_id: str
    document_version: str | None = None
    content_type: str | None = None
    image_id: str | None = None


class Evidence(Citation):
    text: str


class Vision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    readable: bool
    observations: list[str] = Field(max_length=6)
    visible_equipment_id: str | None = None


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["answered", "needs_clarification"]
    answer: str = Field(max_length=4500)
    evidence_ids: list[str] = Field(max_length=8)
    uncertainties: list[str] = Field(max_length=6)
    clarification_question: str | None


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    supported: bool
    conflicting: bool


class Execution(BaseModel):
    request_id: str
    intent: Intent
    mcp_calls: int
    model_calls: int
    processing_time: float
    errors: list[str]
    trace: list[str]


class Answer(BaseModel):
    status: Literal[
        "answered",
        "partial",
        "needs_clarification",
        "access_denied",
        "unsupported",
        "approval_required",
        "unavailable",
        "budget_exceeded",
        "invalid_request",
    ]
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    proposed_action: None = None
    equipment_id: str | None = None
    visual_observations: list[str] = Field(default_factory=list)
    equipment_history: History | None = None
    open_tickets: OpenTickets | None = None
    references_mcp: list[str] = Field(default_factory=list)
    execution_metadata: Execution


class WorkflowState(TypedDict, total=False):
    request_id: str
    user_context: UserContext
    question: str
    image_reference: Path | None
    intent: Intent
    equipment_id: str | None
    retrieved_sources: list[Evidence]
    visual_observations: list[str]
    equipment_history: History | None
    open_tickets: OpenTickets | None
    uncertainties: list[str]
    clarification_question: str | None
    response: Answer
    model_calls: int
    mcp_calls: int
    processing_time: float
    errors: list[str]
    status: str
    answer_text: str
    citations: list[Citation]
    draft: Draft
    wants_history: bool
    wants_tickets: bool
    wants_documents: bool
    trace: list[str]
