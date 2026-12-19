"""Exact fields shared by the human review and the MCP write contract."""

import unicodedata
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints, field_validator

EquipmentID = Annotated[str, StringConstraints(pattern=r"^[A-Z][A-Z0-9-]{2,31}$")]


class TicketContent(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    equipment_id: EquipmentID
    title: Annotated[str, StringConstraints(min_length=1, max_length=120)]
    description: Annotated[str, StringConstraints(min_length=1, max_length=2000)]

    @field_validator("title", "description")
    @classmethod
    def validate_displayable(cls, value: str, info):
        displayed = value if info.field_name == "title" else value.replace("\n", "")
        if not value.strip() or any(unicodedata.category(c).startswith("C") for c in displayed):
            raise ValueError("Le texte doit être lisible et sans caractère de contrôle.")
        return value
