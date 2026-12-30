"""Structured, resumable Ollama review on the isolated synthetic corpus."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import pymupdf
from pydantic import BaseModel, ConfigDict, Field

from app.rag.service import detect_injection
from eval.reranker.dataset_schema import Key, Triplet, contains, fingerprint, words
from eval.reranker.mine_hard_negatives import Evidence, possible_answer
from eval.reranker.validate_dataset import CorpusData, source_page

PROMPTS = Path(__file__).with_name("auto_review_prompts.json")


class GroupJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    group: int
    positive: str = Field(pattern="^[PAU]$")
    quote: str = Field(max_length=180)
    negatives: str = Field(pattern="^[HEFCU]+$", max_length=16)


class BatchJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    groups: list[GroupJudgment] = Field(min_length=1, max_length=4)


class Judgment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    positive: str = Field(pattern="^[PAU]$")
    quote: str = Field(max_length=180)
    negative: str = Field(pattern="^[HEFCU]$")


@dataclass
class SourceAudit:
    corpus: CorpusData

    def __post_init__(self):
        self.pages: dict[tuple[str, str, int, str], str] = {}
        self.types: dict[Key, bool] = {}
        self.table_text_fallbacks: set[Key] = set()

    def page(self, item: Evidence) -> str:
        key = (*item.key[:3], item.origin)
        if key not in self.pages:
            self.pages[key] = source_page(
                self.corpus.pdfs[item.key[:2]],
                item.key[2],
                item.origin,
            )
        return self.pages[key]

    def verified(self, item: Evidence) -> bool:
        if item.key in self.types:
            return self.types[item.key]
        page = self.page(item)
        if item.kind == "table_row":
            parts = [part for part in item.text.splitlines() if "||" in part]
            expected = [tuple(words(cell) for cell in line.split("||")) for line in parts]
            with pymupdf.open(self.corpus.pdfs[item.key[:2]]) as pdf:
                table = pdf[item.key[2] - 1].find_tables()
                detected = [
                    [tuple(words(cell or "") for cell in line) for line in area.extract()]
                    for area in table.tables
                ]
            valid = bool(expected) and any(
                all(row in area for row in expected) for area in detected
            )
            if not valid and parts:
                # Text may contain intact adjacent cells even when the table geometry is partial.
                valid = contains(page, " ".join(parts).replace("||", " "))
                if valid:
                    self.table_text_fallbacks.add(item.key)
        elif item.kind == "image_description":
            caption = item.text.split("Légende :", 1)[-1].strip()
            valid = contains(page, caption)
        else:
            valid = contains(page, item.text)
            if not valid:
                source_tokens = iter(words(page))
                valid = all(token in source_tokens for token in words(item.text))
        self.types[item.key] = valid
        return valid

    def check(self, row: Triplet) -> str | None:
        p = self.corpus.evidence.get(row.positive_key)
        n = self.corpus.evidence.get(row.negative_key)
        if p is None or n is None:
            return "reference"
        if (
            (row.positive_text, row.negative_text) != (p.text, n.text)
            or any(self.corpus.partition.get(item.equipment) != row.split for item in (p, n))
            or (row.equipment_group_id, row.equipment_family) != (p.equipment, p.family)
        ):
            return "reference"
        if any(detect_injection(item.text) for item in (p, n)):
            return "instruction"
        if not any(
            contains(p.text, anchor) and contains(self.page(p), anchor)
            for anchor in row.answer_anchors
        ):
            return "answer"
        if not self.verified(p) or not self.verified(n):
            return "source"
        if possible_answer(p, n, row.answer_anchors):
            return "false_negative"
        return None

    def quote_supported(self, row: Triplet, quote: str) -> bool:
        p = self.corpus.evidence[row.positive_key]
        return bool(
            words(quote)
            and contains(p.text, quote)
            and contains(self.page(p), quote)
            and any(contains(quote, anchor) for anchor in row.answer_anchors)
        )


def decode_batch(content: str, sizes: list[int]) -> BatchJudgment:
    result = json.loads(content)
    expected = [f"g{i}" for i in range(1, len(sizes) + 1)]
    if not isinstance(result, dict) or set(result) != set(expected):
        raise ValueError("Sortie Ollama avec groupes absents ou inattendus.")
    groups = []
    for i, key in enumerate(expected, 1):
        entry = result[key]
        if not isinstance(entry, dict) or not isinstance(entry.get("negatives"), list):
            raise ValueError("Sortie Ollama avec liste de négatifs absente.")
        labels = entry["negatives"]
        if any(not isinstance(label, str) or label not in set("HEFCU") for label in labels):
            raise ValueError("Sortie Ollama avec étiquette de négatif invalide.")
        groups.append(entry | {"group": i, "negatives": "".join(labels)})
    batch = BatchJudgment.model_validate({"groups": groups})
    if [len(item.negatives) for item in batch.groups] != sizes:
        raise ValueError("Sortie Ollama avec un nombre de négatifs inattendu.")
    return batch


def response_schema(sizes: list[int]) -> dict:
    groups = {}
    for i, size in enumerate(sizes, 1):
        properties = {
            "positive": {"enum": list("PAU")},
            "quote": {"type": "string", "maxLength": 180},
            "negatives": {
                "type": "array",
                "minItems": size,
                "maxItems": size,
                "items": {"enum": list("HEFCU")},
            },
        }
        groups[f"g{i}"] = {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }
    return {
        "type": "object",
        "properties": groups,
        "required": list(groups),
        "additionalProperties": False,
    }


def group_payload(group: list[Triplet], audit: SourceAudit, challenge: bool, index: int) -> dict:
    def evidence(key, text, include_page):
        item = audit.corpus.evidence[key]
        result = {"reference": list(key[:3]), "model": item.equipment, "text": text}
        if include_page:
            result["page"] = audit.page(item)[:4200]
        return result

    first = group[0]
    payload = {
        "group": index,
        "question": first.question,
        "positive": evidence(first.positive_key, first.positive_text, challenge),
        "anchors": first.answer_anchors,
        "negatives": [evidence(row.negative_key, row.negative_text, challenge) for row in group],
    }
    return payload


class LocalJudge:
    def __init__(self, base_url: str, model: str, work: Path):
        url = urlsplit(base_url.rstrip("/"))
        if (
            url.scheme != "http"
            or url.hostname not in {"127.0.0.1", "::1"}
            or url.username
            or url.password
            or url.path
            or url.query
            or url.fragment
        ):
            raise ValueError("La validation exige une URL Ollama HTTP de boucle locale.")
        self.client = httpx.Client(base_url=str(url.geturl()), timeout=55, trust_env=False)
        self.model = model
        models = self.client.get("/api/tags").raise_for_status().json()["models"]
        self.digest = next((m["digest"] for m in models if m["name"] == model), None)
        if not self.digest:
            raise ValueError("Le modèle local configuré est absent. Aucun téléchargement lancé.")
        self.prompts = json.loads(PROMPTS.read_text(encoding="utf-8"))
        self.work = work
        self.work.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.failures = 0

    def request(self, payload: list[dict], stage: str, sizes: list[int]) -> BatchJudgment:
        system = self.prompts[stage]
        body = {
            "model": self.model,
            "system": system,
            "prompt": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            "format": response_schema(sizes),
            "stream": False,
            "keep_alive": "8m",
            "options": {"temperature": 0, "seed": 314, "num_ctx": 8192, "num_predict": 540},
        }
        tag = fingerprint([self.digest, body])
        target = self.work / (tag + ".json")
        if target.is_file():
            return decode_batch(target.read_text(encoding="utf-8"), sizes)
        self.calls += 1
        result = self.client.post("/api/generate", json=body).raise_for_status().json()
        answer = decode_batch(result["response"], sizes)
        temporary = target.with_suffix(".part")
        temporary.write_text(result["response"], encoding="utf-8")
        temporary.replace(target)
        return answer

    def judge(self, groups: list[list[Triplet]], audit: SourceAudit, stage: str) -> dict:
        challenge = stage == "challenge"
        sizes = [len(group) for group in groups]
        payload = [group_payload(group, audit, challenge, i) for i, group in enumerate(groups, 1)]
        try:
            answer = self.request(payload, stage, sizes)
        except (httpx.HTTPError, ValueError, KeyError):
            self.failures += 1
            if len(groups) > 1:
                return {
                    key: value
                    for group in groups
                    for key, value in self.judge([group], audit, stage).items()
                }
            if len(groups[0]) > 3:
                group = groups[0]
                middle = len(group) // 2
                return self.judge([group[:middle]], audit, stage) | self.judge(
                    [group[middle:]],
                    audit,
                    stage,
                )
            # Missing judgments remain unverified; never infer an acceptance.
            return {}
        return {
            row.triplet_id: Judgment(
                positive=item.positive,
                quote=re.sub(r"\s+", " ", item.quote).strip(),
                negative=negative,
            )
            for group, item in zip(groups, answer.groups, strict=True)
            for row, negative in zip(group, item.negatives, strict=True)
        }
