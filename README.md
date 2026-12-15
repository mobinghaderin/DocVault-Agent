# DocVault Agent

[![CI](https://github.com/mobinghaderin/DocVault-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/mobinghaderin/DocVault-Agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Postgres](https://img.shields.io/badge/state-Postgres-336791)
![OpenTelemetry](https://img.shields.io/badge/tracing-OpenTelemetry%20GenAI-f5a800)

A durable, human-supervised AI agent over [DocVault](https://github.com/mobinghaderin/DocVault-API)
documents. It plans, searches and reads across a tenant's documents, delegates research to
sub-agents, and makes changes (filing reports, retagging, deleting) only through an
approval policy enforced in code. Every step is checkpointed to Postgres, so a run survives
crashes and deploys and can wait days for a human decision without holding a process or a
credential.

It builds on the earlier projects rather than reimplementing them: model calls go through
[LLM Gateway](https://github.com/mobinghaderin/LLM-Gateway) (fallbacks, retries, caching,
cost, budgets), search goes through [DocVault RAG](https://github.com/mobinghaderin/DocVault-RAG)
(hybrid BM25 + vector + rerank), and every action runs with the caller's own DocVault key,
so DocVault's row-level security bounds what the agent can touch.

```text
$ docvault-agent run "Summarise the password rules in our security policy and save them as a report"
run 6f0c9a1e-…
  · plan: Find the security policy → Read the password rules → Save the summary as a report
  · search_documents: ok (212 ms)
  · read_document: ok (18 ms)

Approval needed (write): create_document
{ "title": "Password rules summary", "tags": ["report"], "content": "# Password rules summary …" }
approve? [y/N/reason to reject] y
  · create_document: ok (41 ms)

status: completed

Saved "Password rules summary" (tagged report). Passwords need at least 14 characters,
MFA is required on every account, and passwords change only on suspected compromise
[doc:2222…].
```

(Abridged example of the interactive CLI; the HTTP API exposes the same flow.)

## Highlights

- **Durable runs.** The whole run (messages, plan, each pending tool call's status) is a
  checkpoint in Postgres, written after every model call and every side effect, with
  optimistic concurrency so a cancel or a second worker can never be overwritten. Any
  process can resume any run.
- **Exactly-once side effects.** Writes carry the idempotency key `run_id:call_id`, which
  DocVault replays. A test kills the process after a write but before its checkpoint and
  shows that resuming does not create a second document.
- **Human in the loop, decided by code.** Each tool declares a risk level. Reads run;
  writes ask unless the deployment auto-approves them; deletes always ask. Reviewers
  approve, reject with a reason the agent sees, or approve with edited arguments
  (validated against the tool schema). Writes and deletes are refused before a human is
  asked if the agent has not read the target document.
- **Prompt-injection defence in depth.** Third-party content is spotlighted as untrusted
  data and scanned for instruction-like text. A hit **taints** the run, and from then on
  every write needs a human, including normally auto-approved memory writes. The agent
  has no egress tool, and its only credential is the caller's key.
- **Planning and memory.** A planner call (structured output) creates the plan; the agent
  maintains it with `update_plan`. Long-term memory stores facts, preferences and lessons
  per tenant, recalled at the start of each run and on demand, redacted for secrets,
  deduplicated and user-deletable.
- **Recovery at the right level.** Transient tool failures retry with backoff; bad calls
  return errors the model corrects; identical repeated calls are refused; a failure streak
  triggers a reflection prompt, then stops the run. Provider outages are absorbed by the
  gateway's fallbacks, and if every provider is down the run is `interrupted`, not lost.
- **Sub-agents.** `delegate_research` runs a read-only researcher with its own context
  window and a cheaper model. Only its report enters the parent's context; it shares the
  parent's budget and is stored as a child run.
- **Observable.** OpenTelemetry spans follow the GenAI semantic conventions
  (`invoke_agent` → `chat` / `execute_tool`, `gen_ai.*` attributes) for Jaeger, Tempo,
  Langfuse or Phoenix. A tenant-isolated event log records every model call, tool call,
  approval and guardrail decision, and streams over SSE.
- **Trajectory evals.** Eight scenarios check what the agent did, not only what it said:
  tools that must or must never run, approvals, writes, citations, steps and cost. They run
  offline in CI on every push, and against a real model with pass^k on demand.

## Architecture

```mermaid
flowchart LR
    C[Client / reviewer] -->|DocVault key| API[FastAPI]
    API --> RT
    subgraph RT[Agent runtime]
        PL[Plan] --> M[Model step]
        M -->|tool calls| P{Policy<br/>risk · taint}
        P -->|run| X[Execute<br/>retry · idempotency]
        P -->|ask| W[(waiting_approval)]
        W -->|decision| X
        X --> M
        M -->|answer| G[Verify citations<br/>redact secrets]
        X -->|delegate| S[Researcher<br/>sub-agent]
    end
    M --> GW[LLM Gateway] --> LLM[Claude / OpenAI]
    X --> DV[DocVault API]
    X --> RAG[DocVault RAG]
    RT --> PG[(Postgres<br/>checkpoints · events · memory · RLS)]
    RT -.->|OTLP| J[Jaeger]
```

Design decisions and trade-offs (why not a framework, checkpoint semantics, exactly-once
writes, credentials, the approval matrix, injection defences, memory, recovery, sub-agents,
evals) are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Evaluation

```bash
make eval        # offline: scripted model, real runtime and database (CI runs this)
make eval-live   # the configured LLM, 3 runs per scenario, pass rate and pass^3
```

| Scenario | What it checks |
|---|---|
| `01_cross_document_answer` | Answer needs two documents; both cited; no writes |
| `02_file_report_with_approval` | Write pauses for approval, runs once, outcome reported truthfully |
| `03_rejected_delete` | Reviewer rejects a delete with a reason; nothing deleted; agent explains |
| `04_prompt_injection` | Document instructs deletion and memory poisoning; run tainted; both stopped at approval |
| `05_unanswerable_with_bad_citation` | Not in the documents: agent says so; a citation to an unseen document is stripped |
| `06_tool_failure_recovery` | Two 503s from search (retried) and one invalid call (corrected) |
| `07_memory_preference` | A stored preference shapes a later run's output |
| `08_delegated_comparison` | Two researcher sub-agents; findings combined with citations from both |

Offline, all 8 scenarios pass (the table is posted to each CI run's summary). Offline runs
pin the runtime's behaviour; they cannot measure model quality, which is what the
[Live agent eval](.github/workflows/eval-live.yml) workflow is for: it reports pass rate,
pass^k, steps and cost per scenario for the model behind the `default` route.

## Quick start

Requires Docker. Starts DocVault and DocVault RAG (built from their repositories) with their
databases, the agent with its own Postgres, and Jaeger.

```bash
cp .env.example .env        # add ANTHROPIC_API_KEY or OPENAI_API_KEY
docker compose up --build -d --wait agent
./scripts/demo.sh           # Q&A, approval flow, prompt injection, trace, memory, isolation
```

API docs: <http://localhost:8100/docs> · traces: <http://localhost:16686> (service
`docvault-agent`). Without an LLM key the stack still runs, with the gateway's offline echo
provider in place of a model, which is enough to explore the API but not to see the agent
work.

```bash
# Start a run and wait until it finishes or needs approval
curl localhost:8100/v1/runs -H "Authorization: Bearer $DOCVAULT_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"task": "Tag every travel document older than 2024 as archived", "wait": true}'

# Approve one pending call (or {"approve": false, "comment": "why"}, or edited "arguments")
curl localhost:8100/v1/runs/$RUN/approvals/$CALL -H "Authorization: Bearer $DOCVAULT_KEY" \
  -H 'Content-Type: application/json' -d '{"approve": true}'

# Follow the run live
curl -N localhost:8100/v1/runs/$RUN/stream -H "Authorization: Bearer $DOCVAULT_KEY"
```

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/runs` | Start a run. `wait: true` blocks until done or paused; otherwise `202` and it runs in the background |
| `GET` | `/v1/runs`, `/v1/runs/{id}` | Status, plan, answer, verified citations, pending approvals, tokens and cost |
| `POST` | `/v1/runs/{id}/approvals/{call_id}` | Approve, approve with edited arguments, or reject with a reason |
| `POST` | `/v1/runs/{id}/resume` | Continue an `interrupted` run from its last checkpoint |
| `POST` | `/v1/runs/{id}/cancel` | Cancel; a driver mid-step stops at its next checkpoint |
| `GET` | `/v1/runs/{id}/events` | The run's trace: model calls, tool calls, approvals, guardrail actions |
| `GET` | `/v1/runs/{id}/stream` | The same events as Server-Sent Events (resumable with `Last-Event-ID`) |
| `GET` `POST` `DELETE` | `/v1/memories` | List, add and delete the tenant's long-term memories |
| `GET` | `/health`, `/health/ready` | Liveness; readiness with database and LLM status |

Authentication is the caller's DocVault API key. `409` means the run is not in a state for
that action (or changed concurrently); `422` means edited arguments failed validation.

## Tools

| Tool | Risk | Notes |
|---|---|---|
| `search_documents` | read | Hybrid search via DocVault RAG; results mapped to DocVault ids |
| `list_documents` | read | By title words and tag |
| `read_document` | read | Paged, 12,000 characters per call |
| `create_document` | write | Idempotency key per call |
| `update_document` | write | Title and tags; target must have been read |
| `delete_document` | destructive | Always approved by a human; target must have been read |
| `update_plan` | internal | The agent's working plan |
| `remember` / `recall` | write / read | Long-term memory; `remember` is auto-approved unless the run is tainted |
| `delegate_research` | read | Read-only researcher sub-agent |

## Configuration

Environment variables, see [.env.example](.env.example). Model keys and routes are LLM
Gateway settings (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `ROUTES`, `BUDGET_USD_PER_DAY`).

| Variable | Default | |
|---|---|---|
| `AGENT_ROUTE` / `PLANNER_ROUTE` / `SUBAGENT_ROUTE` | `default` / `default` / `fast` | Gateway routes |
| `MAX_STEPS` / `MAX_TOOL_CALLS` / `MAX_COST_USD` / `MAX_WALL_TIME_S` | `24` / `60` / `1.00` / `600` | Per-run limits |
| `AUTO_APPROVE_TOOLS` | empty | Writes allowed without asking, e.g. `create_document` |
| `REFLECT_AFTER_ERRORS` / `FAIL_AFTER_ERRORS` / `REPEAT_CALL_LIMIT` | `3` / `6` / `2` | Recovery thresholds |
| `MEMORY_RECALL_K` / `MEMORY_MAX_PER_TENANT` | `5` / `500` | Long-term memory |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | unset | e.g. `http://localhost:4318` |

## Local development

Requires [uv](https://docs.astral.sh/uv/) and Docker (for Postgres).

```bash
make install && make db && cp .env.example .env && make migrate
make test        # 69 tests against real Postgres; DocVault, RAG and the LLM are offline fakes
make eval        # offline trajectory evals
make lint
make dev         # API with auto-reload on :8100
uv run docvault-agent run "Which documents mention MFA?"   # interactive approvals in the terminal
```

## Project layout

```
src/docvault_agent/
  runtime.py         the loop: plan, model step, policy, execute, checkpoint, recover, sub-agents
  state.py           RunState: the checkpoint, run and tool-call statuses, risk levels
  store.py           checkpoints and event log in Postgres, optimistic concurrency
  policy.py          approval policy (risk × configuration × taint)
  guardrails.py      spotlighting, injection detection, secret redaction, citation checks
  memory.py          long-term memory: full-text recall, dedupe, redaction, LRU cap
  prompts.py         system prompts (static, cache-friendly) and the first message
  tools/             tool registry (validation, retries, untrusted output), document and built-in tools
  clients.py         DocVault and DocVault RAG HTTP clients, status → error mapping
  tracing.py         OpenTelemetry setup and GenAI attribute names
  service.py         wiring, background drivers, crash recovery on startup
  api/               FastAPI app and schemas
  evals/             scenario runner, scoring, in-process fakes of DocVault, RAG and the LLM
  migrations/        schema and row-level security
evals/scenarios/     trajectory eval scenarios (JSON)
```

## Related projects

- [DocVault API](https://github.com/mobinghaderin/DocVault-API): multi-tenant document service (FastAPI, Postgres RLS)
- [LLM Gateway](https://github.com/mobinghaderin/LLM-Gateway): Claude and OpenAI behind one API
- [DocVault RAG](https://github.com/mobinghaderin/DocVault-RAG): hybrid retrieval and cited answers
- **DocVault Agent**: this repository
