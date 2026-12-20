"""Command-line entry point with identity set by the local launcher."""

import argparse
import asyncio
import sys
from pathlib import Path

from app.orchestration.contracts import local_user_context
from app.orchestration.graph import run_request


def main() -> None:
    if sys.argv[1:2] == ["ticket"]:
        from app.orchestration.ticket_cli import main as ticket_main

        ticket_main(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description="Consultation documentaire et maintenance MCP.")
    parser.add_argument("question")
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    result = asyncio.run(run_request(args.question, local_user_context(), args.image))
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
