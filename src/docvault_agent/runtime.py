"""The agent runtime: a durable plan-and-act loop with human approval gates.

One run moves through explicit states, and every transition is a checkpoint:

    start ──▶ plan ──▶ ┌─▶ model call ──▶ tool calls? ──no──▶ verify answer ──▶ completed
                       │                     │yes
                       │       policy: run / ask ──ask──▶ waiting_approval ──(human)──┐
                       │                     │run                                     │
                       └──── results ◀── execute (retry, idempotency key) ◀───────────┘

Design rules:

* **The checkpoint is the truth.** The loop keeps no state outside `RunState`, and saves
  after each model call and after each tool execution. Any process can resume any run.
* **Side effects are exactly-once in effect.** A write carries the idempotency key
  `run_id:call_id`; if the process dies after the write but before the checkpoint, the
  re-execution is replayed by DocVault instead of applied twice.
* **No credentials at rest.** The caller's DocVault key lives only in memory while the run
  is being driven. A run that is interrupted, or waits for approval, is continued by its
  owner's next request, which brings the key again.
* **Errors are information.** Tool failures go back to the model; repeated failures
  trigger a reflection prompt, then stop the run. Provider outages (after the gateway's
  own retries and fallbacks) leave the run `interrupted`, ready to resume.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID

from llm_gateway import ChatRequest, Gateway, Message
from llm_gateway.errors import (
    AllProvidersFailedError,
    BudgetExceededError,
    ContextOverflowError,
    GatewayError,
    StructuredOutputError,
)
from llm_gateway.types import ChatResponse, StopReason
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, Field

from docvault_agent import tracing as t
from docvault_agent.clients import AuthError, DocVaultClient, RagClient
from docvault_agent.config import Settings
from docvault_agent.guardrails import fingerprint, redact_secrets, verify_citations
from docvault_agent.memory import MemoryStore
from docvault_agent.policy import ApprovalPolicy, Decision
from docvault_agent.prompts import (
    AGENT_SYSTEM,
    PLANNER_SYSTEM,
    RESEARCHER_SYSTEM,
    initial_message,
    research_message,
)
from docvault_agent.state import CallStatus, PendingCall, PlanStep, Risk, RunState, RunStatus
from docvault_agent.store import ConflictError, Event, RunStore
from docvault_agent.tools.base import Outcome, ToolContext, ToolRegistry
from docvault_agent.tools.builtin import builtin_tools
from docvault_agent.tools.docvault import document_tools

log = logging.getLogger(__name__)

AGENT_NAME = "docvault-agent"
RESEARCHER_NAME = "researcher"
RESEARCH_TOOLS = {"search_documents", "list_documents", "read_document", "recall"}
PREVIEW_CHARS = 400


class InvalidRunStateError(Exception):
    """The requested transition is not possible from the run's current status."""


class _Plan(BaseModel):
    steps: list[str] = Field(description="1 to 7 short, concrete steps.")


@dataclass(slots=True)
class Profile:
    """What differs between the main agent and a sub-agent."""

    name: str
    system: str
    registry: ToolRegistry
    route: str
    max_steps: int
    max_cost_usd: float
    may_ask: bool = True  # sub-agents are read-only and never wait for a human


@dataclass(slots=True)
class Research:
    text: str
    documents: list[str]


@dataclass(slots=True)
class _Run:
    state: RunState
    version: int
    api_key: str
    profile: Profile
    events: list[Event] = field(default_factory=list)

    def emit(self, type_: str, **data: object) -> None:
        self.events.append(Event(type_, data))


def _now() -> datetime:
    return datetime.now(UTC)


class AgentRuntime:
    def __init__(
        self,
        settings: Settings,
        *,
        gateway: Gateway,
        store: RunStore,
        memory: MemoryStore,
        docvault: DocVaultClient,
        rag: RagClient,
        registry: ToolRegistry | None = None,
        today: Callable[[], datetime] = _now,
    ) -> None:
        self.settings = settings
        self.gateway = gateway
        self.store = store
        self.memory = memory
        self.docvault = docvault
        self.rag = rag
        self.registry = registry or ToolRegistry([*document_tools(), *builtin_tools()])
        self.policy = ApprovalPolicy(set(settings.auto_approve_tools))
        self._today = today
        self._tracer = t.tracer()

    # ---- profiles ------------------------------------------------------------------------

    def _agent_profile(self) -> Profile:
        return Profile(
            AGENT_NAME,
            AGENT_SYSTEM,
            self.registry,
            self.settings.agent_route,
            self.settings.max_steps,
            self.settings.max_cost_usd,
        )

    # ---- lifecycle: the operations the API exposes --------------------------------------

    async def start(self, tenant_id: UUID, task: str) -> RunState:
        state = RunState(tenant_id=tenant_id, task=task)
        await self.store.create(state, [Event("run_started", {"task": task})])
        return state

    async def drive(self, tenant_id: UUID, run_id: UUID, api_key: str) -> RunState:
        """Advance a run until it finishes or needs a human. Safe to call at any time."""
        state, version = await self.store.load(tenant_id, run_id)
        if state.status is not RunStatus.RUNNING:
            return state
        run = _Run(state, version, api_key, self._agent_profile())
        await self._advance(run)
        return run.state

    async def decide(
        self,
        tenant_id: UUID,
        run_id: UUID,
        call_id: str,
        *,
        approve: bool,
        arguments: dict | None = None,
        comment: str | None = None,
    ) -> RunState:
        """Record a human decision on one tool call awaiting approval."""
        state, version = await self.store.load(tenant_id, run_id)
        if state.status is not RunStatus.WAITING_APPROVAL:
            raise InvalidRunStateError(f"run is {state.status}, not waiting for approval")
        pending = state.find_pending(call_id)
        if pending is None or pending.status is not CallStatus.AWAITING_APPROVAL:
            raise InvalidRunStateError(f"tool call {call_id!r} is not awaiting approval")
        event: dict[str, object] = {"call_id": call_id, "tool": pending.call.name}
        if approve:
            if arguments is not None and arguments != pending.call.arguments:
                edited = pending.call.model_copy(update={"arguments": arguments})
                if (problem := self.registry.validate(edited, state)) is not None:
                    raise ValueError(problem)
                pending.call = edited
                pending.edited = True
            pending.status = CallStatus.APPROVED
        else:
            pending.status = CallStatus.REJECTED
        pending.reviewer_comment = comment
        event |= {"approved": approve, "edited": pending.edited, "comment": comment}
        if not state.awaiting():
            state.status = RunStatus.RUNNING
            state.started_at = _now()
        await self.store.save(state, version, [Event("approval_decided", event)])
        return state

    async def resume(self, tenant_id: UUID, run_id: UUID) -> RunState:
        state, version = await self.store.load(tenant_id, run_id)
        if state.status is not RunStatus.INTERRUPTED:
            raise InvalidRunStateError(
                f"only interrupted runs can be resumed (run is {state.status})"
            )
        state.status = RunStatus.RUNNING
        state.started_at = _now()
        state.error = None
        await self.store.save(state, version, [Event("run_resumed", {})])
        return state

    async def cancel(self, tenant_id: UUID, run_id: UUID) -> RunState:
        state, version = await self.store.load(tenant_id, run_id)
        if state.status.terminal:
            raise InvalidRunStateError(f"run already {state.status}")
        state.status = RunStatus.CANCELLED
        # A driver still working on this run will hit a version conflict and stop.
        await self.store.save(state, version, [Event("run_cancelled", {})])
        return state

    # ---- the loop ------------------------------------------------------------------------

    async def _advance(self, run: _Run) -> None:
        profile = run.profile
        with self._tracer.start_as_current_span(f"invoke_agent {profile.name}") as span:
            span.set_attribute(t.OPERATION, "invoke_agent")
            span.set_attribute(t.AGENT_NAME, profile.name)
            span.set_attribute(t.AGENT_ID, str(run.state.id))
            span.set_attribute(t.CONVERSATION_ID, str(run.state.parent_id or run.state.id))
            try:
                while run.state.status is RunStatus.RUNNING:
                    if reason := self._over_budget(run):
                        self._fail(run, reason)
                    elif run.state.pending:
                        await self._process_pending(run)
                    elif not run.state.messages:
                        await self._begin(run)
                    else:
                        await self._model_step(run)
                    await self._commit(run)
            except ConflictError:
                log.info("run %s changed elsewhere; this driver stops", run.state.id)
                return
            except AuthError as exc:
                await self._stop(run, RunStatus.INTERRUPTED, str(exc))
            except (AllProvidersFailedError, BudgetExceededError) as exc:
                # Every provider (after retries and fallbacks) is down, or the daily LLM
                # budget is spent: nothing is wrong with the run itself. Resume later.
                await self._stop(run, RunStatus.INTERRUPTED, f"LLM unavailable: {exc}")
            except (ContextOverflowError, GatewayError) as exc:
                await self._stop(run, RunStatus.FAILED, f"{type(exc).__name__}: {exc}")
            span.set_attribute("docvault_agent.status", run.state.status.value)
            span.set_attribute("docvault_agent.steps", run.state.totals.steps)
            span.set_attribute("docvault_agent.cost_usd", run.state.totals.cost_usd)
            if run.state.status is RunStatus.FAILED:
                span.set_status(Status(StatusCode.ERROR, run.state.error or "failed"))

    async def _commit(self, run: _Run) -> None:
        run.version = await self.store.save(run.state, run.version, run.events)
        run.events = []

    async def _stop(self, run: _Run, status: RunStatus, error: str) -> None:
        log.warning("run %s %s: %s", run.state.id, status, error)
        run.state.status = status
        run.state.error = error
        run.emit(f"run_{status.value}", error=error)
        await self._commit(run)

    def _fail(self, run: _Run, reason: str) -> None:
        run.state.status = RunStatus.FAILED
        run.state.error = reason
        run.emit("run_failed", error=reason)

    def _over_budget(self, run: _Run) -> str | None:
        s, p = run.state, run.profile
        if s.totals.steps >= p.max_steps:
            return f"step limit reached ({p.max_steps} model calls)"
        if s.totals.cost_usd >= p.max_cost_usd:
            return f"cost limit reached (${s.totals.cost_usd:.4f} of ${p.max_cost_usd:.2f})"
        if s.totals.tool_calls >= self.settings.max_tool_calls:
            return f"tool call limit reached ({self.settings.max_tool_calls})"
        if s.elapsed_s() > self.settings.max_wall_time_s:
            return f"time limit reached ({self.settings.max_wall_time_s:.0f}s)"
        return None

    # ---- step: begin (memory recall + planning) -------------------------------------------

    async def _begin(self, run: _Run) -> None:
        state = run.state
        memories = await self.memory.recall(
            state.tenant_id, state.task, k=self.settings.memory_recall_k
        )
        state.recalled_memories = [m.content for m in memories]
        if memories:
            run.emit("memory_recalled", memories=state.recalled_memories)
        state.plan = await self._plan(run)
        run.emit("plan_created", plan=[s.description for s in state.plan])
        state.messages = [
            Message.user(
                initial_message(
                    state.task, state.plan, state.recalled_memories, self._today().date()
                )
            )
        ]

    async def _plan(self, run: _Run) -> list[PlanStep]:
        """Plan first: a cheap call that makes the run legible and steerable.

        A planning failure is not a run failure: the agent starts with a one-step plan
        and can still build a better one with update_plan.
        """
        tools = "\n".join(f"- {s.name}: {s.description}" for s in self.registry.specs())
        request = ChatRequest(
            system=PLANNER_SYSTEM.format(tools=tools),
            messages=[Message.user(f"Task: {run.state.task}")],
            max_tokens=1024,
        )
        try:
            result = await self.gateway.structured(
                request, _Plan, route=self.settings.planner_route, caller=str(run.state.tenant_id)
            )
            steps = [s.strip() for s in result.output.steps if s.strip()][:7]
            self._account(run, result.response)
        except (StructuredOutputError, AllProvidersFailedError) as exc:
            run.emit("plan_fallback", error=str(exc))
            steps = []
        if not steps:
            steps = [run.state.task[:300]]
        return [PlanStep(id=i, description=d) for i, d in enumerate(steps, 1)]

    # ---- step: model call ---------------------------------------------------------------

    async def _model_step(self, run: _Run) -> None:
        state, profile = run.state, run.profile
        request = ChatRequest(
            system=profile.system,
            messages=state.messages,
            tools=profile.registry.specs(),
            max_tokens=self.settings.max_output_tokens,
            cache_key=str(state.tenant_id),
        )
        with self._tracer.start_as_current_span(f"chat {profile.route}") as span:
            span.set_attribute(t.OPERATION, "chat")
            span.set_attribute(t.REQUEST_MODEL, profile.route)
            response = await self.gateway.chat(
                request, route=profile.route, caller=str(state.tenant_id)
            )
            span.set_attribute(t.PROVIDER, response.provider)
            span.set_attribute(t.RESPONSE_MODEL, response.model)
            span.set_attribute(t.RESPONSE_ID, response.id)
            span.set_attribute(t.FINISH_REASONS, [response.stop_reason.value])
            span.set_attribute(t.INPUT_TOKENS, response.usage.total_input_tokens)
            span.set_attribute(t.OUTPUT_TOKENS, response.usage.output_tokens)
            span.set_attribute(t.CACHE_READ_TOKENS, response.usage.cache_read_tokens)
            span.set_attribute("docvault_agent.cost_usd", response.cost_usd)
        state.totals.steps += 1
        self._account(run, response)
        run.emit(
            "model_call",
            step=state.totals.steps,
            model=f"{response.provider}:{response.model}",
            stop_reason=response.stop_reason.value,
            tool_calls=[c.name for c in response.tool_calls],
            input_tokens=response.usage.total_input_tokens,
            cache_read_tokens=response.usage.cache_read_tokens,
            output_tokens=response.usage.output_tokens,
            cost_usd=response.cost_usd,
            latency_ms=response.latency_ms,
            fallback_from=response.fallback_from,
            text=redact_secrets(response.text[:PREVIEW_CHARS]).text,
        )
        state.messages.append(response.to_message())

        if response.tool_calls:
            truncated = response.stop_reason is StopReason.MAX_TOKENS
            state.pending = [
                PendingCall(call=c, risk=profile.registry.risk(c.name)) for c in response.tool_calls
            ]
            if truncated:
                # Arguments cut off by the output limit parse as valid but wrong objects.
                # Never execute them; tell the model instead.
                for p in state.pending:
                    p.status, p.is_error = CallStatus.DONE, True
                    p.result = (
                        "Not executed: your output was cut off mid tool call. Send a shorter call."
                    )
            return
        if response.stop_reason is StopReason.REFUSAL:
            self._fail(run, "the model declined the task")
            return
        if response.stop_reason is StopReason.MAX_TOKENS:
            state.messages.append(
                Message.user(
                    "Your reply was cut off. Give the complete final answer, more briefly."
                )
            )
            return
        self._finish(run, response.text)

    def _account(self, run: _Run, response: ChatResponse) -> None:
        totals = run.state.totals
        totals.model_calls += 1
        totals.input_tokens += response.usage.input_tokens + response.usage.cache_write_tokens
        totals.cache_read_tokens += response.usage.cache_read_tokens
        totals.output_tokens += response.usage.output_tokens
        totals.cost_usd = round(totals.cost_usd + response.cost_usd, 6)

    def _finish(self, run: _Run, text: str) -> None:
        state = run.state
        redaction = redact_secrets(text.strip())
        check = verify_citations(redaction.text, state.documents_read)
        if redaction.kinds:
            run.emit("guardrail", kind="secret_redacted", where="answer", found=redaction.kinds)
        if check.invalid:
            run.emit("guardrail", kind="citation_removed", document_ids=check.invalid)
        state.answer = check.text
        state.citations = check.valid
        state.status = RunStatus.COMPLETED
        run.emit(
            "run_completed",
            citations=check.valid,
            steps=state.totals.steps,
            tool_calls=state.totals.tool_calls,
            cost_usd=state.totals.cost_usd,
        )

    # ---- step: tool calls ---------------------------------------------------------------

    async def _process_pending(self, run: _Run) -> None:
        state, profile = run.state, run.profile
        limit = self.settings.repeat_call_limit
        for p in state.pending:
            if p.status is not CallStatus.PROPOSED:
                continue
            tool = profile.registry.get(p.call.name)
            problem = profile.registry.validate(p.call, state)
            if problem is None and state.call_counts.get(fingerprint(p.call), 0) >= limit:
                problem = (
                    f"not executed: you already made this exact {p.call.name} call {limit} "
                    "times and the result will not change. Try something different."
                )
                run.emit("guardrail", kind="repeated_call", tool=p.call.name)
            if problem is not None or tool is None:
                self._record(run, p, Outcome(problem or "unknown tool", is_error=True))
                continue
            verdict = self.policy.decide(tool, state)
            if verdict.decision is Decision.ASK and profile.may_ask:
                p.status = CallStatus.AWAITING_APPROVAL
                run.emit(
                    "approval_requested",
                    call_id=p.call.id,
                    tool=p.call.name,
                    risk=p.risk.value,
                    arguments=p.call.arguments,
                    reason=verdict.reason,
                )
            elif verdict.decision is Decision.ASK:
                self._record(run, p, Outcome("not available to the researcher", is_error=True))
            else:
                p.status = CallStatus.APPROVED

        if state.awaiting():
            state.status = RunStatus.WAITING_APPROVAL
            return

        for p in state.pending:
            if p.status is CallStatus.REJECTED:
                reason = p.reviewer_comment or "no reason given"
                self._record(
                    run,
                    p,
                    Outcome(
                        f"The user rejected this action ({reason}). It was not performed.",
                        is_error=True,
                    ),
                )
        approved = [p for p in state.pending if p.status is CallStatus.APPROVED]
        if approved and all(p.risk is Risk.READ for p in approved):
            # Independent reads run concurrently; results keep the model's order.
            outcomes = await asyncio.gather(*(self._execute(run, p) for p in approved))
            for p, outcome in zip(approved, outcomes, strict=True):
                self._record(run, p, outcome)
        else:
            for p in approved:
                self._record(run, p, await self._execute(run, p))
                # Checkpoint after every side effect, before the next one starts.
                await self._commit(run)

        state.messages.extend(
            Message.tool_result(p.call.id, p.result or "", is_error=p.is_error)
            for p in state.pending
        )
        state.pending = []
        self._recover_or_fail(run)

    async def _execute(self, run: _Run, p: PendingCall) -> Outcome:
        ctx = ToolContext(
            state=run.state,
            idempotency_key=f"{run.state.id}:{p.call.id}",
            api_key=run.api_key,
            runtime=self,
        )
        with self._tracer.start_as_current_span(f"execute_tool {p.call.name}") as span:
            span.set_attribute(t.OPERATION, "execute_tool")
            span.set_attribute(t.TOOL_NAME, p.call.name)
            span.set_attribute(t.TOOL_CALL_ID, p.call.id)
            span.set_attribute(t.TOOL_TYPE, "function")
            span.set_attribute("docvault_agent.risk", p.risk.value)
            outcome = await run.profile.registry.execute(p.call, ctx)
            span.set_attribute("docvault_agent.attempts", outcome.attempts)
            if outcome.is_error:
                span.set_status(Status(StatusCode.ERROR, outcome.content[:200]))
        if p.edited:
            outcome.content = (
                "Note: the user edited the arguments before approving; it ran with "
                f"{json.dumps(p.call.arguments)}.\n{outcome.content}"
            )
        return outcome

    def _record(self, run: _Run, p: PendingCall, outcome: Outcome) -> None:
        state = run.state
        executed = p.status is CallStatus.APPROVED
        p.status, p.result, p.is_error = CallStatus.DONE, outcome.content, outcome.is_error
        if executed:
            state.totals.tool_calls += 1
            key = fingerprint(p.call)
            state.call_counts[key] = state.call_counts.get(key, 0) + 1
        for doc in outcome.documents:
            if doc.lower() not in state.documents_read:
                state.documents_read.append(doc.lower())
        state.consecutive_errors = state.consecutive_errors + 1 if outcome.is_error else 0
        if outcome.injection_signals:
            state.tainted = True
            run.emit(
                "guardrail",
                kind="prompt_injection_detected",
                tool=p.call.name,
                signals=outcome.injection_signals,
            )
        if outcome.redactions:
            run.emit(
                "guardrail", kind="secret_redacted", where=p.call.name, found=outcome.redactions
            )
        run.emit(
            "tool_result",
            call_id=p.call.id,
            tool=p.call.name,
            arguments=p.call.arguments,
            executed=executed,
            is_error=outcome.is_error,
            attempts=outcome.attempts,
            duration_ms=outcome.duration_ms,
            preview=outcome.content[:PREVIEW_CHARS],
        )

    def _recover_or_fail(self, run: _Run) -> None:
        """Escalate a streak of failed tool calls: reflect first, then stop."""
        state, settings = run.state, self.settings
        notes: list[str] = []
        if state.consecutive_errors >= settings.fail_after_errors:
            self._fail(run, f"{state.consecutive_errors} tool calls failed in a row")
            return
        if (
            state.consecutive_errors
            and state.consecutive_errors % settings.reflect_after_errors == 0
        ):
            notes.append(
                f"The last {state.consecutive_errors} tool calls failed. Stop and reflect: what "
                "is going wrong? Revise the plan with update_plan and try a different approach, "
                "or give your best final answer and explain what you could not do."
            )
            run.emit("reflection", consecutive_errors=state.consecutive_errors)
        if state.totals.steps == run.profile.max_steps - 1:
            notes.append("You have one model call left: give your final answer now, without tools.")
        if notes and state.messages:
            last = state.messages[-1]
            last.content += "\n\n[runtime] " + " ".join(notes)

    # ---- sub-agent -----------------------------------------------------------------------

    async def research(self, parent: RunState, question: str, *, api_key: str) -> Research:
        """Run a read-only researcher in its own context window (orchestrator-worker).

        The researcher's transcript never enters the parent's context, only its report, so
        the parent can fan out several investigations without filling its window. It shares
        the parent's cost budget, and is stored as a child run for the audit trail.
        """
        child = RunState(tenant_id=parent.tenant_id, parent_id=parent.id, task=question)
        child.messages = [Message.user(research_message(question, self._today().date()))]
        child.plan = [PlanStep(id=1, description=question[:300])]
        version = await self.store.create(child, [Event("run_started", {"task": question})])
        remaining = max(self.settings.max_cost_usd - parent.totals.cost_usd, 0.0)
        profile = Profile(
            RESEARCHER_NAME,
            RESEARCHER_SYSTEM,
            self.registry.subset(RESEARCH_TOOLS),
            self.settings.subagent_route,
            self.settings.subagent_max_steps,
            remaining,
            may_ask=False,
        )
        run = _Run(child, version, api_key, profile)
        await self._advance(run)
        for name in ("model_calls", "input_tokens", "cache_read_tokens", "output_tokens"):
            setattr(parent.totals, name, getattr(parent.totals, name) + getattr(child.totals, name))
        parent.totals.cost_usd = round(parent.totals.cost_usd + child.totals.cost_usd, 6)
        parent.tainted = parent.tainted or child.tainted
        if child.status is RunStatus.COMPLETED and child.answer:
            return Research(child.answer, child.documents_read)
        return Research(
            f"The researcher could not finish ({child.error or child.status}). "
            "Partial findings are not available; try a narrower question or search directly.",
            child.documents_read,
        )
