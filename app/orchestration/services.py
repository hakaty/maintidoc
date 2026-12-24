"""Bounded process retrieval and local Ollama adapters."""

import asyncio
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import TypeVar
from urllib.parse import urlsplit

import yaml
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.llm_factory import get_llm, get_vlm
from app.orchestration.budget import Budget, BudgetExceededError
from app.orchestration.contracts import Draft, Evidence, Review, Vision

PROMPTS = Path("prompts/e2_2")
T = TypeVar("T", bound=BaseModel)


class OperationError(RuntimeError):
    pass


async def worker(
    budget: Budget,
    operation: str,
    question: str,
    image: Path | None,
    *,
    timeout: float | None = None,
) -> dict:
    budget.remaining()
    payload = json.dumps(
        {
            "operation": operation,
            "question": question,
            "image": str(image) if image else None,
        }
    ).encode()
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-B",
        "-m",
        "app.orchestration.retrieval_worker",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env={
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            **os.environ,
            "HF_HUB_OFFLINE": "1",
        },
    )
    try:
        remaining = budget.remaining()
        async with asyncio.timeout(min(timeout, remaining) if timeout is not None else remaining):
            raw, _ = await process.communicate(payload)
        if process.returncode:
            raise OperationError("retrieval_unavailable")
        try:
            result = json.loads(raw)
        except ValueError:
            raise OperationError("retrieval_unavailable") from None
        if "error" in result:
            raise OperationError(result["error"])
        return result
    finally:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()


class Services:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings

    async def retrieve(self, question: str, image: Path | None, budget: Budget) -> list[Evidence]:
        try:
            result = await worker(budget, "documents", question, image, timeout=8)
        except (TimeoutError, OperationError):
            budget.remaining()
            try:
                result = await worker(budget, "lexical", question, None, timeout=5)
            except TimeoutError:
                budget.remaining()
                raise OperationError("retrieval_unavailable") from None
        return [Evidence.model_validate(item) for item in result["sources"]]

    async def vision(self, image: Path, budget: Budget) -> Vision:
        result = await worker(budget, "image", "", image)
        return await self._model(budget, "visual_analysis_v1", Vision, {}, image=result["image"])

    async def draft(self, data: dict, budget: Budget) -> Draft:
        return await self._model(budget, "answer_v1", Draft, data)

    async def review(self, data: dict, budget: Budget) -> Review:
        return await self._model(budget, "evidence_check_v1", Review, data)

    async def _model(
        self,
        budget: Budget,
        name: str,
        schema: type[T],
        data: dict,
        image: str | None = None,
    ) -> T:
        try:
            original = self.settings or get_settings()
            url = urlsplit(original.ollama_base_url)
            if url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1", "localhost"}:
                raise OperationError("local_model_required")
            settings = original.model_copy(
                update={"llm_provider": "ollama", "ollama_keep_alive": "0" if image else "20s"}
            )
            config = yaml.safe_load((PROMPTS / f"{name}.yaml").read_text(encoding="utf-8"))
            content = config["instruction"] + "\n" + json.dumps(data, ensure_ascii=False)
            # Streamlit creates a fresh asyncio loop for each consultation.
            # An HTTP connection from the previous loop cannot be reused.
            model = get_vlm(settings) if image else get_llm(settings, reuse_client=False)
            if image:
                content = [
                    {"type": "text", "text": content},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
                ]
            budget.reserve("model")
            try:
                async with asyncio.timeout(min(22.0, budget.remaining())):
                    reply = await model.ainvoke(
                        [HumanMessage(content=content)],
                        stream=False,
                        format=schema.model_json_schema(),
                        options={
                            "temperature": 0,
                            "num_predict": 85 if schema is Review else 250,
                            "num_ctx": 4096,
                        },
                    )
            except TimeoutError:
                budget.remaining()
                raise OperationError("local_model_timeout") from None
            return schema.model_validate_json(reply.text)
        except (BudgetExceededError, TimeoutError, OperationError):
            raise
        except Exception:
            raise OperationError("invalid_or_unavailable_model") from None
