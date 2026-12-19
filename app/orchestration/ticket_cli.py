"""Trusted local launcher for reviewing and resolving a ticket draft."""

import argparse
import asyncio
import os
from uuid import UUID

import psycopg

from app.mcp.config import MaintenanceSettings
from app.orchestration.tickets import TicketWorkflow, setup_ticket_checkpoints


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Validation locale d’un ticket de maintenance.")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("init", help="Initialiser les checkpoints après la migration MCP.")
    draft = commands.add_parser("draft", help="Créer un brouillon et interrompre LangGraph.")
    replace = commands.add_parser(
        "replace", help="Révoquer un brouillon et demander une validation."
    )
    replace.add_argument("workflow_id", type=UUID)
    for command in (draft, replace):
        command.add_argument("--equipment", required=True, help="Identifiant de l’équipement.")
        command.add_argument("--title", required=True)
        command.add_argument("--observation", required=True)
    for action in ("show", "decide", "resume"):
        command = commands.add_parser(action)
        command.add_argument("workflow_id", type=UUID)
    args = parser.parse_args(argv)
    try:
        settings = MaintenanceSettings()
    except ValueError:
        parser.exit(1, "Configuration de maintenance invalide.\n")
    if args.action == "init":
        try:
            asyncio.run(setup_ticket_checkpoints(settings))
        except psycopg.Error:
            parser.exit(1, "Initialisation des checkpoints indisponible.\n")
        print("Checkpoints LangGraph initialisés.")
        return

    user_id = os.getenv("MAINTIDOC_MCP_USER_ID", "").strip()
    if not user_id:
        parser.exit(1, "Une identité locale de confiance est requise.\n")
    workflow = TicketWorkflow(settings, user_id)
    if args.action == "draft":
        outcome = asyncio.run(workflow.start(args.equipment, args.title, args.observation))
    elif args.action == "replace":
        outcome = asyncio.run(
            workflow.replace(args.workflow_id, args.equipment, args.title, args.observation)
        )
    elif args.action == "resume":
        outcome = asyncio.run(workflow.resume(args.workflow_id))
    else:
        outcome = asyncio.run(workflow.review(args.workflow_id))
        if (
            args.action == "decide"
            and outcome.status == "awaiting_approval"
            and outcome.decision is None
        ):
            print(outcome.model_dump_json(indent=2, exclude_none=True), flush=True)
            try:
                submitted = input("Pour ce contenu exact, saisissez approuver ou refuser : ")
                submitted = submitted.strip()
            except (EOFError, KeyboardInterrupt):
                submitted = ""
            if submitted not in {"approuver", "refuser"}:
                parser.exit(1, "Aucune décision enregistrée.\n")
            decision = "approve" if submitted == "approuver" else "reject"
            outcome = asyncio.run(workflow.resume(args.workflow_id, decision, outcome.draft))
    print(outcome.model_dump_json(indent=2, exclude_none=True))
