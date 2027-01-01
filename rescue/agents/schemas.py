"""Structured outputs: every agent answers with one of these, never free text."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DroneDecision(BaseModel):
    action: Literal["explore", "return_to_base", "hold"] = Field(
        description="explore = fly to one of the candidate targets; return_to_base = go recharge; hold = stay"
    )
    candidate: int | None = Field(None, description="the i of the chosen candidate when action is explore")
    reason: str = Field(description="one short sentence, at most 15 words")
    request_reassignment: bool = Field(
        False, description="true if this drone should not keep its sector (for example: not enough battery, sector done, fire)"
    )
    message_to_commander: str | None = Field(None, description="optional short report for the commander")


class Assignment(BaseModel):
    drone_id: int
    sector_id: int
    reason: str


class CommanderPlan(BaseModel):
    assignments: list[Assignment] = Field(description="one entry per drone that should get a (new) sector")
    summary: str = Field(description="one or two sentences on the plan")
