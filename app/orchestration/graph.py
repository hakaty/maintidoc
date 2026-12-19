"""A finite, read-only maintenance graph. Models cannot choose tools or identities."""

import asyncio
import re
import unicodedata
from collections.abc import Callable
from contextlib import aclosing
from pathlib import Path
from time import monotonic
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from app.mcp.client import History, OpenTickets, ProtocolError, open_maintenance
from app.orchestration.budget import Budget, BudgetExceededError
from app.orchestration.contracts import (
    Answer,
    Citation,
    Draft,
    Execution,
    UserContext,
    WorkflowState,
)
from app.orchestration.services import OperationError, Services

EQUIPMENT_ID = re.compile(r"\b(?:PUMP|COMP)-[0-9]{3}\b", re.I)
WRITES = re.compile(
    r"\b(?:creer|cree|creation|ouvrir|ouvre|soumettre|rediger|prepare[rz]?|nouveau)\b"
)
DOC = re.compile(
    r"\b(?:alarme|voyant|manuel|documentation|explique[rz]?|cause|figure|panneau|photo)\b"
)


def equipment_candidates(text: str) -> set[str]:
    return {match.upper() for match in EQUIPMENT_ID.findall(text)}


def normalize(text: str) -> str:
    return "".join(
        character
        for character in unicodedata.normalize("NFD", text.casefold())
        if not unicodedata.combining(character)
    )


def request_intent(question: str, image: Path | None) -> WorkflowState:
    text = normalize(question)
    history = bool(re.search(r"\b(?:historique|interventions?|dernieres reparations)\b", text))
    tickets = bool(re.search(r"\btickets?\b", text))
    if tickets and (
        WRITES.search(text)
        or re.search(r"\b(?:fermer|cloturer|modifier|supprimer|annuler)\b", text)
    ):
        return {"intent": "ticket_request"}
    if re.search(r"\b(?:piloter|demarrer|redemarrer|arreter|commande machine)\b", text) and not (
        re.search(r"\b(?:comment|manuel|procedure|pourquoi)\b", text)
    ):
        return {"intent": "unsupported_request"}
    documentary = not (history or tickets) or bool(image) or bool(DOC.search(text))
    if history and tickets or (history or tickets) and documentary:
        intent = "combined_question"
    elif history:
        intent = "equipment_history"
    elif tickets:
        intent = "open_tickets"
    else:
        intent = "image_question" if image else "documentary_question"
    return {
        "intent": intent,
        "wants_history": history,
        "wants_tickets": tickets,
        "wants_documents": documentary,
    }


def clarify(question: str) -> WorkflowState:
    return {
        "status": "needs_clarification",
        "clarification_question": question,
        "answer_text": question,
    }


def evidence_map(state: WorkflowState) -> dict:
    return {f"S{i}": item for i, item in enumerate(state.get("retrieved_sources", []), start=1)}


def documentary_question(state: WorkflowState) -> str:
    question = state["question"]
    if state["intent"] != "combined_question":
        return question
    # Equipment identifiers and maintenance requests are handled separately by MCP.
    parts = re.split(r"\s+(?:et\s+)?(?=consult(?:e|er|ez)\b)", question, maxsplit=1, flags=re.I)
    return parts[0].strip() or question


def relevant_excerpt(text: str, question: str, limit: int = 800) -> str:
    # Prefer the exact passage around shared terms over truncating a chunk's preamble.
    terms = {word[:5] for word in re.findall(r"\b\w{4,}\b", normalize(question))}
    lines = text.splitlines(keepends=True)
    if not lines:
        return text[:limit]
    overlaps = [
        terms & {word[:5] for word in re.findall(r"\b\w{4,}\b", normalize(line))} for line in lines
    ]
    start = max(
        range(len(lines)),
        key=lambda index: (
            len(overlaps[index]),
            len(set().union(*overlaps[index : index + 3])),
        ),
    )
    return "".join(lines[max(0, start - 1) :]).strip()[:limit]


def is_exact_quote(question: str, answer: str, source: str) -> bool:
    if not re.search(r"\b(?:mot pour mot|mot a mot|textuellement)\b", normalize(question)):
        return False
    anchors = re.findall(r"«\s*([^«»]+?)\s*»", question)
    if len(anchors) != 1:
        return False
    anchor = " ".join(anchors[0].split())
    excerpt = " ".join(answer.strip().strip('«»"“”').split())
    return len(anchor) >= 24 and excerpt.startswith(anchor) and excerpt in " ".join(source.split())


def documentary_excerpt(state: WorkflowState, code: str) -> WorkflowState:
    if state.get("image_reference"):
        return {
            **clarify(
                "Pouvez-vous préciser le code affiché et la référence du manuel de cet équipement ?"
            ),
            "errors": [*state.get("errors", []), code],
        }
    sources = state["retrieved_sources"][:1]
    question = documentary_question(state)
    excerpts = "\n\n".join(
        f"« {relevant_excerpt(source.text, question, limit=500)} »" for source in sources
    )
    return {
        "status": "partial",
        "answer_text": (
            "La réponse documentaire n’a pas été vérifiée. Extraits du manuel :\n\n" + excerpts
        ),
        "citations": [Citation.model_validate(source.model_dump()) for source in sources],
        "errors": state.get("errors", []) + [code],
    }


def finalize(state: WorkflowState, budget: Budget) -> Answer:
    history, tickets = state.get("equipment_history"), state.get("open_tickets")
    status = state.get("status", "answered")
    errors = state.get("errors", [])
    message = state.get("answer_text", "")
    references = []
    if history:
        references.append("get_equipment_history")
        message += f"\nHistorique MCP — {len(history.interventions)} intervention(s)."
    if tickets:
        references.append("get_open_tickets")
        message += f"\nTickets MCP — {len(tickets.tickets)} ticket(s) non clos."
    if "mcp_unavailable" in errors:
        message += "\nLa consultation MCP est indisponible."
        if status == "answered":
            status = "partial" if state.get("citations") or references else "unavailable"
    if "document_access_denied" in errors:
        message += "\nL’accès documentaire local n’est pas activé."
        if status == "answered":
            status = "partial" if references else "access_denied"
    uncertainties = list(state.get("uncertainties", []))
    if state.get("citations") and references:
        uncertainties.append(
            "Le manuel local et l’équipement fictif MCP sont des sources distinctes."
        )
    return Answer(
        status=status,
        answer=message.strip(),
        citations=state.get("citations", []),
        uncertainties=uncertainties,
        clarification_question=state.get("clarification_question"),
        equipment_id=state.get("equipment_id"),
        visual_observations=state.get("visual_observations", []),
        equipment_history=history,
        open_tickets=tickets,
        references_mcp=references,
        execution_metadata=Execution(
            request_id=state["request_id"],
            intent=state.get("intent", "unsupported_request"),
            mcp_calls=budget.mcp_calls,
            model_calls=budget.model_calls,
            processing_time=round(monotonic() - budget.started, 3),
            errors=errors,
            trace=state.get("trace", []),
        ),
    )


def build_graph(budget: Budget, services: Services, mcp_factory: Callable = open_maintenance):
    graph = StateGraph(WorkflowState)

    def validate(state: WorkflowState) -> WorkflowState:
        if not state["question"].strip() or len(state["question"]) > 4000:
            return {
                "status": "invalid_request",
                "answer_text": "La question doit contenir de 1 à 4 000 caractères.",
            }
        return {}

    def access(state: WorkflowState) -> WorkflowState:
        if not state["user_context"].user_id:
            return {
                "status": "access_denied",
                "answer_text": "Une identité locale de confiance est requise.",
            }
        return {}

    def analyze(state: WorkflowState) -> WorkflowState:
        return request_intent(state["question"], state.get("image_reference"))

    def identify(state: WorkflowState) -> WorkflowState:
        if state.get("intent") == "ticket_request":
            return {
                "status": "approval_required",
                "answer_text": (
                    "La création d’un ticket exige une validation humaine. "
                    "Utilisez la commande locale `ticket draft`."
                ),
            }
        if state.get("intent") == "unsupported_request":
            return {
                "status": "unsupported",
                "answer_text": "La demande dépasse le rôle documentaire.",
            }
        candidates = equipment_candidates(state["question"])
        if state.get("wants_history") or state.get("wants_tickets"):
            if len(candidates) > 1:
                return clarify("Quel équipement unique souhaitez-vous consulter ?")
            if not candidates:
                if state.get("image_reference"):
                    return {}
                return clarify("Quel est l’identifiant exact de l’équipement ?")
        return {"equipment_id": next(iter(candidates)) if len(candidates) == 1 else None}

    async def analyze_image(state: WorkflowState) -> WorkflowState:
        try:
            result = await services.vision(state["image_reference"], budget)
        except OperationError as exc:
            if str(exc) == "image_unreadable":
                return clarify("Pouvez-vous fournir une image lisible du panneau ou de la plaque ?")
            return {
                "status": "unavailable",
                "errors": [str(exc)],
                "answer_text": "L’analyse locale de l’image est indisponible.",
            }
        if not result.readable:
            return clarify("Pouvez-vous fournir une photo plus nette du repère à examiner ?")
        update: WorkflowState = {"visual_observations": result.observations}
        if state.get("wants_history") or state.get("wants_tickets"):
            explicit = state.get("equipment_id")
            visible = result.visible_equipment_id
            if not explicit or visible and visible.upper() != explicit:
                return {
                    **update,
                    **clarify(
                        "Pouvez-vous confirmer l’identifiant exact de l’équipement photographié ?"
                    ),
                }
        return update

    async def consult(state: WorkflowState) -> WorkflowState:
        output: WorkflowState = {}
        equipment_id = state.get("equipment_id")
        if not equipment_id:
            return clarify("Quel est l’identifiant exact de l’équipement ?")
        try:
            async with mcp_factory(state["user_context"].user_id, budget) as client:
                for wanted, tool in (
                    (state["wants_history"], "get_equipment_history"),
                    (state["wants_tickets"], "get_open_tickets"),
                ):
                    if not wanted:
                        continue
                    result = await client.read(tool, equipment_id)
                    if result.error == "access_denied":
                        return {
                            "status": "access_denied",
                            "answer_text": "Accès à cet équipement refusé.",
                        }
                    if result.error == "not_found":
                        return clarify(
                            "Équipement introuvable. Pouvez-vous vérifier son identifiant ?"
                        )
                    if result.error:
                        return {**output, "errors": ["mcp_unavailable"]}
                    if isinstance(result.data, History):
                        output["equipment_history"] = result.data
                    elif isinstance(result.data, OpenTickets):
                        output["open_tickets"] = result.data
        except (TimeoutError, ProtocolError):
            budget.remaining()
            return {**output, "errors": ["mcp_unavailable"]}
        return output

    async def retrieve(state: WorkflowState) -> WorkflowState:
        errors = list(state.get("errors", []))
        if not state["user_context"].local_document_access:
            return {"errors": errors + ["document_access_denied"]}
        try:
            # When a question already specifies a documentary topic and a
            # maintenance lookup, the VLM provides the visual observations.
            # Avoid a second visual encoder for that combined path.
            image = state.get("image_reference") if state["intent"] == "image_question" else None
            question = documentary_question(state)
            if state.get("visual_observations"):
                observations = " ".join(state["visual_observations"])
                question = f"{question}\n{observations[:400]}"
            sources = await services.retrieve(question, image, budget)
        except OperationError as exc:
            return {
                "status": "partial"
                if state.get("equipment_history") or state.get("open_tickets")
                else "unavailable",
                "errors": errors + [str(exc)],
                "answer_text": "La recherche documentaire est indisponible.",
            }
        if not sources:
            return clarify("Quelle référence du manuel ou quel repère dois-je rechercher ?")
        return {"retrieved_sources": sources}

    async def generate(state: WorkflowState) -> WorkflowState:
        try:
            draft = await services.draft(
                {
                    "question": documentary_question(state),
                    "observations": state.get("visual_observations", []),
                    "preuves": {
                        key: relevant_excerpt(item.text, documentary_question(state))
                        for key, item in evidence_map(state).items()
                    },
                },
                budget,
            )
        except OperationError as exc:
            return documentary_excerpt(state, str(exc))
        if draft.status == "needs_clarification":
            if not (draft.clarification_question or "").strip():
                return documentary_excerpt(state, "invalid_documentary_clarification")
            if state.get("image_reference"):
                return clarify(draft.clarification_question)
            recovered = documentary_excerpt(state, "documentary_clarification")
            return {
                **recovered,
                "status": "needs_clarification",
                "clarification_question": draft.clarification_question,
                "answer_text": f"{draft.clarification_question}\n\n{recovered['answer_text']}",
            }
        return {"draft": draft}

    async def verify(state: WorkflowState) -> WorkflowState:
        draft: Draft = state["draft"]
        available = evidence_map(state)
        keys = list(dict.fromkeys(draft.evidence_ids))
        inline_refs = re.findall(r"\[\s*(S\d+)\s*\]", draft.answer, flags=re.I)
        if (
            not draft.answer.strip()
            or not keys
            or not set(keys) <= available.keys()
            or any(ref.upper() not in keys for ref in inline_refs)
        ):
            return clarify(
                "Les citations proposées sont invérifiables. Quel passage dois-je vérifier ?"
            )
        question = documentary_question(state)
        citations = [Citation.model_validate(available[key].model_dump()) for key in keys]
        if len(keys) == 1 and is_exact_quote(question, draft.answer, available[keys[0]].text):
            return {"answer_text": draft.answer, "citations": citations}
        try:
            review = await services.review(
                {
                    "question": question,
                    "réponse": draft.answer,
                    "preuves_citées": {
                        key: relevant_excerpt(available[key].text, documentary_question(state))
                        for key in keys
                    },
                    "autres_preuves": {
                        key: relevant_excerpt(item.text, documentary_question(state))
                        for key, item in available.items()
                        if key not in keys
                    },
                    "observations": state.get("visual_observations", []),
                },
                budget,
            )
        except OperationError as exc:
            return documentary_excerpt(state, str(exc))
        if not review.supported and not review.conflicting:
            recovered = documentary_excerpt(state, "unsupported_documentary_answer")
            if recovered.get("clarification_question"):
                return recovered
            question = "Pouvez-vous préciser le modèle ou la rubrique du manuel à vérifier ?"
            return {
                **recovered,
                "status": "needs_clarification",
                "clarification_question": question,
                "answer_text": f"{question}\n\n{recovered['answer_text']}",
            }
        if not review.supported or review.conflicting:
            return clarify(
                "Les preuves sont insuffisantes ou contradictoires. "
                "Quel modèle ou passage faut-il comparer ?"
            )
        return {
            "answer_text": draft.answer,
            "uncertainties": draft.uncertainties,
            "citations": citations,
        }

    def route(state: WorkflowState) -> str:
        if state.get("status"):
            return "finalize_response"
        if state.get("image_reference") and "analyze_image" not in state.get("trace", []):
            return "analyze_image"
        if (state.get("wants_history") or state.get("wants_tickets")) and (
            "consult_mcp" not in state.get("trace", [])
        ):
            return "consult_mcp"
        return "retrieve_documents" if state.get("wants_documents") else "finalize_response"

    def add(name, handler):
        async def traced(state):
            budget.remaining()
            update = (
                await handler(state) if asyncio.iscoroutinefunction(handler) else handler(state)
            )
            trace = [*state.get("trace", []), name]
            return {**update, "trace": trace}

        graph.add_node(name, traced)

    for name, handler in (
        ("validate_request", validate),
        ("verify_access", access),
        ("analyze_request", analyze),
        ("identify_equipment", identify),
        ("analyze_image", analyze_image),
        ("consult_mcp", consult),
        ("retrieve_documents", retrieve),
        ("generate_answer", generate),
        ("verify_evidence", verify),
    ):
        add(name, handler)

    def complete(state):
        state = {**state, "trace": [*state["trace"], "finalize_response"]}
        response = finalize(state, budget)
        metadata = response.execution_metadata
        return {
            "response": response,
            "trace": state["trace"],
            "mcp_calls": metadata.mcp_calls,
            "model_calls": metadata.model_calls,
            "processing_time": metadata.processing_time,
            "status": response.status,
        }

    graph.add_node("finalize_response", complete)
    graph.add_edge(START, "validate_request")

    def stop_at(state, next_node):
        return "finalize_response" if state.get("status") else next_node

    for source, destination in (
        ("validate_request", "verify_access"),
        ("verify_access", "analyze_request"),
        ("generate_answer", "verify_evidence"),
    ):
        graph.add_conditional_edges(
            source,
            lambda state, target=destination: stop_at(state, target),
            [destination, "finalize_response"],
        )
    graph.add_edge("analyze_request", "identify_equipment")
    graph.add_conditional_edges(
        "identify_equipment",
        route,
        ["analyze_image", "consult_mcp", "retrieve_documents", "finalize_response"],
    )
    graph.add_conditional_edges(
        "analyze_image",
        route,
        ["consult_mcp", "retrieve_documents", "finalize_response"],
    )
    graph.add_conditional_edges(
        "consult_mcp",
        lambda state: (
            "retrieve_documents"
            if not state.get("status") and state["wants_documents"]
            else "finalize_response"
        ),
        ["retrieve_documents", "finalize_response"],
    )
    graph.add_conditional_edges(
        "retrieve_documents",
        lambda state: "generate_answer" if state.get("retrieved_sources") else "finalize_response",
        ["generate_answer", "finalize_response"],
    )
    graph.add_edge("verify_evidence", "finalize_response")
    graph.add_edge("finalize_response", END)
    return graph.compile()


async def run_request(
    question: str,
    user_context: UserContext,
    image: Path | None = None,
    *,
    services: Services | None = None,
    mcp_factory: Callable = open_maintenance,
    seconds: float = 60,
) -> Answer:
    budget = Budget(seconds)
    initial: WorkflowState = {
        "request_id": uuid4().hex,
        "question": question,
        "user_context": user_context,
        "image_reference": image,
    }
    graph = build_graph(budget, services or Services(), mcp_factory)
    current = initial
    try:
        async with (
            asyncio.timeout(budget.remaining()),
            aclosing(
                graph.astream(
                    initial,
                    config={"recursion_limit": 16},
                    stream_mode="values",
                )
            ) as states,
        ):
            async for state in states:
                current = state
            return current["response"]
    except (TimeoutError, BudgetExceededError):
        retained: WorkflowState = {}
        if current.get("retrieved_sources") and not current.get("citations"):
            retained = documentary_excerpt(current, "budget_exceeded")
        return finalize(
            {
                **current,
                **retained,
                "status": "budget_exceeded",
                "errors": current.get("errors", []) + ["budget_exceeded"],
                "answer_text": "Le budget de traitement de la demande est atteint.\n"
                + retained.get("answer_text", ""),
            },
            budget,
        )
