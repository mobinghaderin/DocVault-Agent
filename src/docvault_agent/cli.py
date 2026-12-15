"""Command line: migrate, serve, run a task interactively, and run evals.

docvault-agent migrate
docvault-agent serve --port 8100
docvault-agent run "Compare the travel and security policies on laptops abroad"
docvault-agent eval --scenarios evals/scenarios
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from uuid import UUID

from docvault_agent.config import Settings
from docvault_agent.state import RunState, RunStatus


def _print_state(state: RunState) -> None:
    print(f"\nstatus: {state.status}")
    if state.answer:
        print(f"\n{state.answer}\n")
    if state.error:
        print(f"error: {state.error}")
    t = state.totals
    print(
        f"steps {t.steps} · tool calls {t.tool_calls} · tokens in {t.input_tokens} "
        f"(+{t.cache_read_tokens} cached) out {t.output_tokens} · ${t.cost_usd:.4f}"
    )


def _describe(kind: str, data: dict) -> str | None:
    match kind:
        case "plan_created":
            return "plan: " + " → ".join(data["plan"])
        case "tool_result" if data["executed"]:
            outcome = "error" if data["is_error"] else "ok"
            return f"{data['tool']}: {outcome} ({data['duration_ms']:.0f} ms)"
        case "tool_result":
            return f"{data['tool']}: not run ({data['preview'][:80]})"
        case "guardrail":
            return f"guardrail: {data['kind']}"
        case "reflection":
            return f"reflection after {data['consecutive_errors']} failed calls"
    return None


def _ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


async def _run(args: argparse.Namespace) -> int:
    from docvault_agent.service import AgentService
    from docvault_agent.tracing import setup_tracing

    key = args.key or os.environ.get("DOCVAULT_API_KEY")
    if not key:
        print("set DOCVAULT_API_KEY or pass --key", file=sys.stderr)
        return 2
    settings = Settings()
    provider = setup_tracing(settings)
    svc = await AgentService.create(settings)
    try:
        tenant = await svc.docvault.me(key)
        if args.resume:
            state = await svc.runtime.resume(tenant.tenant_id, UUID(args.resume))
        else:
            state = await svc.runtime.start(tenant.tenant_id, args.task)
        print(f"run {state.id}")
        printed = 0
        while True:
            state = await svc.runtime.drive(tenant.tenant_id, state.id, key)
            for event in await svc.store.events(tenant.tenant_id, state.id, after=printed):
                printed = event.id
                if line := _describe(event.type, event.data):
                    print(f"  · {line}")
            if state.status is not RunStatus.WAITING_APPROVAL:
                break
            for p in state.awaiting():
                print(f"\nApproval needed ({p.risk}): {p.call.name}")
                print(json.dumps(p.call.arguments, indent=2)[:2000])
                answer = _ask("approve? [y/N/reason to reject] ")
                approve = answer.lower() in {"y", "yes"}
                comment = None if approve else (answer if len(answer) > 1 else None)
                state = await svc.runtime.decide(
                    tenant.tenant_id, state.id, p.call.id, approve=approve, comment=comment
                )
        _print_state(state)
        return 0 if state.status is RunStatus.COMPLETED else 1
    finally:
        await svc.aclose()
        if provider is not None:
            provider.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(prog="docvault-agent")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("migrate", help="apply database migrations")
    serve = sub.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8100)
    run = sub.add_parser("run", help="run a task in the terminal, approving actions inline")
    run.add_argument("task", nargs="?", default="")
    run.add_argument("--key", help="DocVault API key (default: $DOCVAULT_API_KEY)")
    run.add_argument("--resume", metavar="RUN_ID", help="resume an interrupted run")
    ev = sub.add_parser("eval", help="run trajectory evals (offline unless --live)")
    ev.add_argument("--scenarios", default="evals/scenarios")
    ev.add_argument("--live", action="store_true", help="use the configured LLM providers")
    ev.add_argument("--repeats", type=int, default=1)
    ev.add_argument("--out", default=".data/eval")
    args = parser.parse_args()

    if args.command == "migrate":
        from docvault_agent.migrate import main as migrate_main

        migrate_main()
    elif args.command == "serve":
        import uvicorn

        uvicorn.run(
            "docvault_agent.api.app:app_factory", factory=True, host=args.host, port=args.port
        )
    elif args.command == "run":
        if not args.task and not args.resume:
            parser.error("give a task or --resume RUN_ID")
        sys.exit(asyncio.run(_run(args)))
    elif args.command == "eval":
        from docvault_agent.evals.runner import main as eval_main

        sys.exit(asyncio.run(eval_main(args)))
