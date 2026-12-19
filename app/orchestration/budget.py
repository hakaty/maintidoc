"""Per-request counters and deadline."""

from dataclasses import dataclass, field
from time import monotonic
from typing import Literal


class BudgetExceededError(Exception):
    pass


@dataclass
class Budget:
    seconds: float = 60
    started: float = field(default_factory=monotonic, init=False)
    mcp_calls: int = field(default=0, init=False)
    model_calls: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not 0 < self.seconds <= 60:
            raise ValueError("Le délai doit être compris entre 0 et 60 secondes.")

    def remaining(self) -> float:
        remaining = self.started + self.seconds - monotonic()
        if remaining <= 0:
            raise BudgetExceededError
        return remaining

    def reserve(self, kind: Literal["mcp", "model"]) -> None:
        self.remaining()
        if kind == "mcp":
            if self.mcp_calls >= 3:
                raise BudgetExceededError
            self.mcp_calls += 1
        else:
            if self.model_calls >= 6:
                raise BudgetExceededError
            self.model_calls += 1
