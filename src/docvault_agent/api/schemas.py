"""HTTP request and response models."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, StringConstraints

from docvault_agent.state import PlanStep, RunState, RunStatus, Totals


class RunIn(BaseModel):
    task: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=4000)]
    wait: bool = Field(
        False,
        description="Block until the run completes or pauses for approval. Default: return "
        "202 immediately and follow progress on /events or /stream.",
    )


class DecisionIn(BaseModel):
    approve: bool
    arguments: dict[str, Any] | None = Field(
        None, description="Approve with these arguments instead of the proposed ones."
    )
    comment: Annotated[str, StringConstraints(max_length=1000)] | None = Field(
        None, description="Shown to the agent. On a rejection, tell it why."
    )


class ApprovalOut(BaseModel):
    call_id: str
    tool: str
    risk: str
    arguments: dict[str, Any]


class RunOut(BaseModel):
    id: UUID
    task: str
    status: RunStatus
    plan: list[PlanStep]
    answer: str | None
    citations: list[str]
    approvals: list[ApprovalOut] = Field(description="Tool calls waiting for your decision")
    totals: Totals
    tainted: bool = Field(description="Content flagged as possible prompt injection was read")
    error: str | None
    created_at: datetime

    @classmethod
    def of(cls, state: RunState) -> RunOut:
        return cls(
            id=state.id,
            task=state.task,
            status=state.status,
            plan=state.plan,
            answer=state.answer,
            citations=state.citations,
            approvals=[
                ApprovalOut(
                    call_id=p.call.id,
                    tool=p.call.name,
                    risk=p.risk.value,
                    arguments=p.call.arguments,
                )
                for p in state.awaiting()
            ],
            totals=state.totals,
            tainted=state.tainted,
            error=state.error,
            created_at=state.created_at,
        )


class RunListItem(BaseModel):
    id: UUID
    task: str
    status: RunStatus
    created_at: datetime
    updated_at: datetime


class EventOut(BaseModel):
    id: int
    type: str
    data: dict[str, Any]
    created_at: datetime


class MemoryIn(BaseModel):
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]
    kind: Literal["fact", "preference", "lesson"] = "preference"


class MemoryOut(BaseModel):
    id: UUID
    content: str
    kind: str
    use_count: int
    created_at: datetime
    last_used_at: datetime


class Problem(BaseModel):
    detail: str
