"""Command-line entry point with identity set by the local launcher."""

import argparse
import asyncio
import os
from pathlib import Path

from app.orchestration.contracts import UserContext
from app.orchestration.graph import run_request


def main() -> None:
    parser = argparse.ArgumentParser(description="Consultation documentaire et maintenance MCP.")
    parser.add_argument("question")
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    context = UserContext(
        user_id=os.getenv("MAINTIDOC_MCP_USER_ID", "").strip() or None,
        local_document_access=os.getenv("MAINTIDOC_LOCAL_DOCUMENT_ACCESS") == "1",
    )
    result = asyncio.run(run_request(args.question, context, args.image))
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
