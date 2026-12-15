"""Run state: the checkpoint that makes a run durable.

Everything the runtime needs to continue a run lives in `RunState`, and the runtime is
written so that *any* checkpoint is a valid place to resume from. In particular, the
tool calls of the current model turn are tracked one by one (`pending`), so a crash
between two tool executions resumes at the next unexecuted call instead of re-running
the whole turn, and a run can sit in `waiting_approval` for days without holding a
process, a connection or a credential.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID, uuid4

from llm_gateway.types import Message, ToolCall
from pydantic import BaseModel, Field


class RunStatus(StrEnum):
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    # The process died or the model provider was down; resumable by the owner.
    INTERRUPTED = "interrupted"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}


class Risk(StrEnum):
    """What a tool can do to the world, which decides how it is supervised."""

    READ = "read"  # no side effects: always allowed
    WRITE = "write"  # creates or changes data: approval unless auto-approved
    DESTRUCTIVE = "destructive"  # deletes or is irreversible: approval, always


class PlanStep(BaseModel):
    id: int
    description: str
    status: Literal["pending", "in_progress", "done", "skipped"] = "pending"


class CallStatus(StrEnum):
    PROPOSED = "proposed"
    AWAITING_APPROVAL = "awaiting_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    DONE = "done"


class PendingCall(BaseModel):
    """One tool call from the current model turn, tracked until its result is recorded."""

    call: ToolCall
    risk: Risk = Risk.READ
    status: CallStatus = CallStatus.PROPOSED
    # Set when a human approves with edited arguments, or rejects with a reason.
    reviewer_comment: str | None = None
    edited: bool = False
    result: str | None = None
    is_error: bool = False

    @property
    def resolved(self) -> bool:
        return self.status is CallStatus.DONE


class Totals(BaseModel):
    steps: int = 0
    model_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


def _now() -> datetime:
    return datetime.now(UTC)


class RunState(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    tenant_id: UUID
    parent_id: UUID | None = None
    task: str
    status: RunStatus = RunStatus.RUNNING
    created_at: datetime = Field(default_factory=_now)
    started_at: datetime = Field(default_factory=_now)

    plan: list[PlanStep] = Field(default_factory=list)
    # Short-term memory: the conversation the model sees. Context-window fitting
    # (dropping, summarising, clearing old tool output) is done per request by the
    # gateway, so the checkpoint always keeps the full history.
    messages: list[Message] = Field(default_factory=list)
    pending: list[PendingCall] = Field(default_factory=list)
    recalled_memories: list[str] = Field(default_factory=list)

    totals: Totals = Field(default_factory=Totals)
    consecutive_errors: int = 0
    # Fingerprints of executed calls (name + canonical arguments) -> times executed.
    call_counts: dict[str, int] = Field(default_factory=dict)
    # Document ids the agent actually read in this run. Answers may only cite these, and
    # destructive actions may only target these.
    documents_read: list[str] = Field(default_factory=list)
    # Set once untrusted content that looks like an instruction has entered the context.
    # From then on, every write needs human approval, auto-approval or not.
    tainted: bool = False

    answer: str | None = None
    citations: list[str] = Field(default_factory=list)
    error: str | None = None

    def awaiting(self) -> list[PendingCall]:
        return [p for p in self.pending if p.status is CallStatus.AWAITING_APPROVAL]

    def find_pending(self, call_id: str) -> PendingCall | None:
        return next((p for p in self.pending if p.call.id == call_id), None)

    def elapsed_s(self) -> float:
        return (_now() - self.started_at).total_seconds()

    def snapshot(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
