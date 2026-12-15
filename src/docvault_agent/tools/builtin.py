"""Agent-internal tools: the plan, long-term memory, and delegation to a sub-agent."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from docvault_agent.state import PlanStep, Risk
from docvault_agent.tools.base import AgentTool, ToolContext, ToolInputError, ToolResult


class StepIn(BaseModel):
    id: int = Field(ge=1)
    description: str = Field(min_length=1, max_length=300)
    status: Literal["pending", "in_progress", "done", "skipped"]


class UpdatePlanArgs(BaseModel):
    steps: list[StepIn] = Field(
        min_length=1, max_length=15, description="The complete plan after your change."
    )


class RememberArgs(BaseModel):
    content: str = Field(
        min_length=3,
        max_length=500,
        description="One self-contained statement worth knowing in future runs.",
    )
    kind: Literal["fact", "preference", "lesson"] = Field(
        description="fact: about the user's documents or organisation; preference: how the "
        "user wants things done; lesson: what worked or failed in a task."
    )


class RecallArgs(BaseModel):
    query: str = Field(min_length=1, max_length=300)


class DelegateArgs(BaseModel):
    question: str = Field(
        min_length=5,
        max_length=1000,
        description="A self-contained research question; the researcher sees nothing else.",
    )


def render_plan(steps: list[PlanStep]) -> str:
    marks = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]", "skipped": "[-]"}
    return "\n".join(f"{marks[s.status]} {s.id}. {s.description}" for s in steps)


async def update_plan(args: UpdatePlanArgs, ctx: ToolContext) -> ToolResult:
    ids = [s.id for s in args.steps]
    if len(set(ids)) != len(ids):
        raise ToolInputError("step ids must be unique")
    ctx.state.plan = [PlanStep(**s.model_dump()) for s in args.steps]
    return ToolResult("Plan updated:\n" + render_plan(ctx.state.plan))


async def remember(args: RememberArgs, ctx: ToolContext) -> ToolResult:
    result = await ctx.runtime.memory.write(
        ctx.state.tenant_id, args.content, args.kind, source_run_id=ctx.state.id
    )
    note = " (secrets were redacted)" if result.redacted else ""
    verb = "Saved" if result.created else "Already known; refreshed"
    return ToolResult(f"{verb}{note}.")


async def recall(args: RecallArgs, ctx: ToolContext) -> ToolResult:
    memories = await ctx.runtime.memory.recall(ctx.state.tenant_id, args.query, k=5)
    if not memories:
        return ToolResult("Nothing relevant in long-term memory.")
    # Memories may have been learned from documents, so they are not fully trusted either.
    return ToolResult(
        [{"memory": m.content, "kind": m.kind, "saved": m.created_at.date()} for m in memories],
        untrusted=True,
    )


async def delegate_research(args: DelegateArgs, ctx: ToolContext) -> ToolResult:
    report = await ctx.runtime.research(ctx.state, args.question, api_key=ctx.api_key)
    return ToolResult(report.text, untrusted=True, documents=report.documents)


def builtin_tools() -> list[AgentTool]:
    return [
        AgentTool(
            "update_plan",
            "Replace your plan: mark steps in_progress/done/skipped, or add, reword and "
            "reorder steps when what you learn changes the approach.",
            UpdatePlanArgs,
            update_plan,
        ),
        AgentTool(
            "remember",
            "Save one durable fact, preference or lesson to long-term memory for future runs. "
            "Only things that will still be true and useful later; never secrets or one-off "
            "details of this task.",
            RememberArgs,
            remember,
            risk=Risk.WRITE,
            # Memory shapes future runs, so a run that has read suspicious content may not
            # write to it unsupervised (memory poisoning).
            auto_approve=True,
        ),
        AgentTool(
            "recall",
            "Search long-term memory from earlier runs.",
            RecallArgs,
            recall,
        ),
        AgentTool(
            "delegate_research",
            "Hand a self-contained research question to a researcher sub-agent with read-only "
            "tools and its own context window. Returns its findings with document ids. Use "
            "for independent sub-questions, e.g. one per policy when comparing several.",
            DelegateArgs,
            delegate_research,
            timeout_s=300.0,
            max_attempts=1,
        ),
    ]
