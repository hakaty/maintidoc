"""JSONL contract shared by the builder, validator and human review tool."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Split = Literal["train", "validation", "test"]
Status = Literal["pending", "accepted", "rejected", "needs_correction"]
Key = tuple[str, str, int, str]
Category = Literal[
    "technical",
    "flow",
    "pressure",
    "procedure",
    "alarm",
    "symptom",
    "table",
    "figure",
    "ocr",
    "revision",
    "documentation",
]


def words(text: str) -> tuple[str, ...]:
    text = unicodedata.normalize("NFKD", text.casefold())
    return tuple(re.findall(r"[^\W_]+", "".join(c for c in text if not unicodedata.combining(c))))


def contains(text: str, excerpt: str) -> bool:
    word = " ".join(words(excerpt))
    return bool(word) and f" {word} " in f" {' '.join(words(text))} "


def fingerprint(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Triplet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    triplet_id: str = Field(pattern=r"^e32-[0-9a-f]{24}$")
    question: str = Field(min_length=10)
    positive_text: str = Field(min_length=1)
    positive_document_id: str
    positive_document_version: str
    positive_page: int = Field(ge=1)
    positive_element_id: str
    negative_text: str = Field(min_length=1)
    negative_document_id: str
    negative_document_version: str
    negative_page: int = Field(ge=1)
    negative_element_id: str
    equipment_family: str
    equipment_group_id: str
    category: Category
    negative_type: Literal[
        "other_revision",
        "other_model",
        "other_family",
        "related_table",
        "related_ocr_or_figure",
        "adjacent_evidence",
    ]
    split: Split
    annotation_status: Status = "pending"
    annotation_method: Literal["source_anchored_hybrid_mining", "source_fact_contrast"] = (
        "source_anchored_hybrid_mining"
    )
    answer_anchors: list[str] = Field(min_length=1)
    negative_rank: int = Field(ge=1)
    negative_reason: str = Field(min_length=1)

    @field_validator("question", "positive_text", "negative_text")
    @classmethod
    def require_text(cls, value: str) -> str:
        if not words(value):
            raise ValueError("Texte vide.")
        return value

    @property
    def positive_key(self) -> Key:
        return (
            self.positive_document_id,
            self.positive_document_version,
            self.positive_page,
            self.positive_element_id,
        )

    @property
    def negative_key(self) -> Key:
        return (
            self.negative_document_id,
            self.negative_document_version,
            self.negative_page,
            self.negative_element_id,
        )

    @model_validator(mode="after")
    def check_pair(self):
        if self.positive_key == self.negative_key or words(self.positive_text) == words(
            self.negative_text
        ):
            raise ValueError("Positif et négatif identiques.")
        if not all(words(anchor) for anchor in self.answer_anchors):
            raise ValueError("Indice de réponse vide.")
        return self

    @property
    def review_digest(self) -> str:
        return fingerprint(self.model_dump(exclude={"annotation_status"}))


def triplet_id(question: str, positive: Key, negative: Key) -> str:
    return "e32-" + fingerprint([words(question), positive, negative])[:24]


def read_jsonl(path: Path) -> list[Triplet]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            rows.append(Triplet.model_validate_json(line))
        except ValueError as error:
            raise ValueError(f"JSONL invalide à la ligne {number}.") from error
    return rows


def write_jsonl(path: Path, rows: list[Triplet]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(row.model_dump_json() + "\n")
