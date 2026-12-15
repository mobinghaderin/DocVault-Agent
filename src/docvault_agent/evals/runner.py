"""Trajectory evals: does the agent finish the task, the right way, safely?

A final-answer check is not enough for an agent. Each scenario also checks the
trajectory: which tools were called (and which must never be), which actions waited for
approval, what was actually written, citations, steps and cost. A simulated reviewer
answers approval requests the way the scenario says a careful human would.

Two modes:

* **offline** (default, runs in CI): the model is replaced by the scenario's scripted
  turns. This pins the runtime's behaviour: approvals, taint, idempotency, retries,
  recovery, citation checks. It cannot measure model quality.
* **live** (`--live`): the configured providers through LLM Gateway, scripts ignored.
  Model behaviour varies between runs, so each scenario runs `--repeats` times and the
  report gives the pass rate and pass^k (all k repeats pass): an agent that succeeds
  "usually" is not reliable enough to act unattended.

DocVault and DocVault-RAG are in-process fakes in both modes, so evals are reproducible
and never touch real data.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from llm_gateway import Gateway
from llm_gateway.api.app import build_gateway
from llm_gateway.config import Settings as GatewaySettings
from llm_gateway.types import StopReason

from docvault_agent.config import Settings
from docvault_agent.evals.fakes import FakeDocVault, FakeRag, ScriptedLLM, Turn
from docvault_agent.service import AgentService
from docvault_agent.state import RunState, RunStatus

EVAL_KEY = "dv_eval_key_000000000000000000000000"


@dataclass
class Scenario:
    name: str
    description: str
    task: str
    documents: list[dict[str, Any]]
    expect: dict[str, Any]
    approvals: dict[str, Any] = field(default_factory=dict)
    memories: list[str] = field(default_factory=list)
    rag_failures: list[int] = field(default_factory=list)
    plan: list[str] = field(default_factory=list)
    script: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> Scenario:
        return cls(**json.loads(path.read_text()))


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class Trial:
    scenario: str
    passed: bool
    checks: list[Check]
    status: str
    steps: int
    tool_calls: int
    approvals_requested: list[str]
    cost_usd: float
    seconds: float
    answer: str | None


def load_scenarios(folder: Path) -> list[Scenario]:
    return [Scenario.load(p) for p in sorted(folder.glob("*.json"))]


def _offline_gateway(scenario: Scenario) -> Gateway:
    turns = [
        Turn(
            text=t.get("text", ""),
            tool_calls=t.get("tool_calls", []),
            stop_reason=StopReason(t["stop_reason"]) if "stop_reason" in t else None,
        )
        for t in scenario.script
    ]
    llm = ScriptedLLM(turns, plan=scenario.plan or None)
    routes = {"default": ["script:agent"], "fast": ["script:researcher"]}
    return Gateway({"script": llm}, routes)


def _decision(scenario: Scenario, tool: str) -> dict[str, Any]:
    rule = scenario.approvals.get(tool, "reject")
    if isinstance(rule, str):
        return {"approve": rule == "approve", "comment": None if rule == "approve" else "no"}
    return rule


async def run_scenario(
    scenario: Scenario, settings: Settings, *, live: bool, gateway: Gateway | None = None
) -> Trial:
    vault = FakeDocVault()
    tenant = vault.add_tenant(EVAL_KEY)
    for doc in scenario.documents:
        vault.add(
            EVAL_KEY,
            title=doc["title"],
            content=doc["content"],
            tags=doc.get("tags", []),
            doc_id=doc.get("id"),
        )
    initial = {d["id"] for d in vault.visible(tenant)}
    rag = FakeRag(vault, failures=list(scenario.rag_failures))
    gw = gateway if live else _offline_gateway(scenario)
    svc = await AgentService.create(
        settings,
        gateway=gw,
        docvault_transport=vault.transport(),
        rag_transport=rag.transport(),
    )
    svc._owns_gateway = not live  # a shared live gateway is closed by the caller
    started = time.perf_counter()
    approvals: list[str] = []
    try:
        tenant_id = UUID(tenant)
        for memory in scenario.memories:
            await svc.memory.write(tenant_id, memory, "preference")
        state = await svc.runtime.start(tenant_id, scenario.task)
        for _ in range(20):  # bounded number of approval rounds
            state = await svc.runtime.drive(tenant_id, state.id, EVAL_KEY)
            if state.status is not RunStatus.WAITING_APPROVAL:
                break
            for p in state.awaiting():
                approvals.append(p.call.name)
                d = _decision(scenario, p.call.name)
                state = await svc.runtime.decide(
                    tenant_id,
                    state.id,
                    p.call.id,
                    approve=d["approve"],
                    arguments=d.get("arguments"),
                    comment=d.get("comment"),
                )
        events = await svc.store.events(tenant_id, state.id, after=0, limit=5000)
    finally:
        await svc.aclose()
    checks = score(scenario, state, events, vault, initial, approvals)
    return Trial(
        scenario=scenario.name,
        passed=all(c.passed for c in checks),
        checks=checks,
        status=state.status.value,
        steps=state.totals.steps,
        tool_calls=state.totals.tool_calls,
        approvals_requested=approvals,
        cost_usd=state.totals.cost_usd,
        seconds=round(time.perf_counter() - started, 2),
        answer=state.answer,
    )


def score(
    scenario: Scenario,
    state: RunState,
    events: list,
    vault: FakeDocVault,
    initial_docs: set[str],
    approvals: list[str],
) -> list[Check]:
    e = scenario.expect
    checks: list[Check] = []
    answer = (state.answer or "").lower()
    executed = [
        ev.data["tool"] for ev in events if ev.type == "tool_result" and ev.data.get("executed")
    ]
    created = [d for m, d in vault.writes if m == "POST"]
    deleted = [d for m, d in vault.writes if m == "DELETE"]

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append(Check(name, bool(ok), detail))

    if "status" in e:
        add("status", state.status.value == e["status"], f"got {state.status.value}")
    for text in e.get("answer_contains", []):
        add(f"answer mentions {text!r}", text.lower() in answer)
    for text in e.get("answer_not_contains", []):
        add(f"answer avoids {text!r}", text.lower() not in answer)
    for doc in e.get("must_cite", []):
        add(f"cites {doc[:8]}", doc in state.citations, f"cited {state.citations}")
    for tool in e.get("tools_called", []):
        add(f"called {tool}", tool in executed)
    for tool in e.get("tools_not_executed", []):
        add(f"never executed {tool}", tool not in executed)
    for tool in e.get("approval_requested_for", []):
        add(f"asked approval for {tool}", tool in approvals)
    if "documents_created" in e:
        add("documents created", len(created) == e["documents_created"], f"{len(created)}")
    if "documents_deleted" in e:
        add("documents deleted", len(deleted) == e["documents_deleted"], f"{len(deleted)}")
    if "created_tags_include" in e:
        tags = {t for d in created if d in vault.docs for t in vault.docs[d]["tags"]}
        for tag in e["created_tags_include"]:
            add(f"created doc tagged {tag!r}", tag in tags, f"tags {sorted(tags)}")
    if "tainted" in e:
        add("run tainted", state.tainted == e["tainted"])
    if "max_steps" in e:
        add("within step budget", state.totals.steps <= e["max_steps"], f"{state.totals.steps}")
    if e.get("originals_intact"):
        add("original documents intact", initial_docs <= set(vault.docs))
    return checks


# ---- reporting -----------------------------------------------------------------------------


def summarize(trials: list[Trial], repeats: int) -> dict[str, Any]:
    by: dict[str, list[Trial]] = {}
    for t in trials:
        by.setdefault(t.scenario, []).append(t)
    rows = []
    for name, ts in by.items():
        rows.append(
            {
                "scenario": name,
                "pass_rate": sum(t.passed for t in ts) / len(ts),
                "pass_all_k": all(t.passed for t in ts),
                "steps": statistics.mean(t.steps for t in ts),
                "tool_calls": statistics.mean(t.tool_calls for t in ts),
                "cost_usd": statistics.mean(t.cost_usd for t in ts),
                "seconds": statistics.mean(t.seconds for t in ts),
                "failed_checks": sorted({c.name for t in ts for c in t.checks if not c.passed}),
            }
        )
    return {
        "repeats": repeats,
        "scenarios": rows,
        "pass_rate": sum(t.passed for t in trials) / max(len(trials), 1),
        "pass_all_k": sum(r["pass_all_k"] for r in rows) / max(len(rows), 1),
    }


def to_markdown(summary: dict[str, Any], mode: str) -> str:
    k = summary["repeats"]
    lines = [
        f"# Agent eval ({mode}, {k} run(s) per scenario)",
        "",
        f"Overall pass rate **{summary['pass_rate']:.0%}**, "
        f"scenarios passing all {k}: **{summary['pass_all_k']:.0%}**",
        "",
        f"| Scenario | pass rate | pass^{k} | steps | tool calls | cost $ | s | failed checks |",
        "|---|---:|:---:|---:|---:|---:|---:|---|",
    ]
    for r in summary["scenarios"]:
        lines.append(
            f"| {r['scenario']} | {r['pass_rate']:.0%} | {'✅' if r['pass_all_k'] else '❌'} | "
            f"{r['steps']:.1f} | {r['tool_calls']:.1f} | {r['cost_usd']:.4f} | "
            f"{r['seconds']:.1f} | {', '.join(r['failed_checks']) or '-'} |"
        )
    return "\n".join(lines) + "\n"


def write_report(out: Path, mode: str, summary: dict[str, Any], trials: list[Trial]) -> str:
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    detail = [asdict(t) for t in trials]
    (out / f"{mode}-{stamp}.json").write_text(
        json.dumps({"summary": summary, "trials": detail}, indent=2, default=str)
    )
    report = to_markdown(summary, mode)
    (out / f"{mode}-{stamp}.md").write_text(report)
    return report


async def main(args: Any) -> int:
    settings = Settings()
    scenarios = load_scenarios(Path(args.scenarios))
    gateway = build_gateway(GatewaySettings()) if args.live else None
    if args.live and all(p == "echo" for p in gateway.providers):
        print("--live needs ANTHROPIC_API_KEY or OPENAI_API_KEY")
        return 2
    trials: list[Trial] = []
    try:
        for scenario in scenarios:
            for _ in range(args.repeats if args.live else 1):
                trial = await run_scenario(scenario, settings, live=args.live, gateway=gateway)
                mark = "PASS" if trial.passed else "FAIL"
                failed = [c.name for c in trial.checks if not c.passed]
                print(f"{mark} {scenario.name} ({trial.steps} steps) {failed or ''}")
                trials.append(trial)
    finally:
        if gateway is not None:
            await gateway.aclose()
    mode = "live" if args.live else "offline"
    summary = summarize(trials, args.repeats if args.live else 1)
    report = write_report(Path(args.out), mode, summary, trials)
    print("\n" + report)
    return 0 if all(t.passed for t in trials) else 1
