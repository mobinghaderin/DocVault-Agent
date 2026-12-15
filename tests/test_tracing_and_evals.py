from pathlib import Path

import pytest
from conftest import script, tc
from test_runtime import run_task

from docvault_agent.evals.runner import load_scenarios, run_scenario, summarize, to_markdown

SCENARIOS = Path(__file__).parent.parent / "evals" / "scenarios"


async def test_spans_follow_genai_conventions_and_nest(make_service, vault, llm, spans):
    doc = vault.add("dv_test_key_a_0000000000000000000000", title="T", content="hotel 180")
    script(
        llm,
        {"tool_calls": [tc("delegate_research", question="hotel limit?")]},
        {"tool_calls": [tc("read_document", document_id=doc["id"], offset=0)]},
        "180",
        "180",
    )
    svc = await make_service()
    state = await run_task(svc, vault, "hotel?")
    finished = {s.name: s for s in spans.get_finished_spans()}
    root = finished["invoke_agent docvault-agent"]
    assert root.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert root.attributes["gen_ai.conversation.id"] == str(state.id)
    tool = finished["execute_tool delegate_research"]
    assert tool.parent.span_id == root.context.span_id
    assert tool.attributes["gen_ai.tool.call.id"] == "call_1"
    researcher = finished["invoke_agent researcher"]
    assert researcher.parent.span_id == tool.context.span_id
    # Sub-agent spans share the parent's conversation id, so one trace query finds both.
    assert researcher.attributes["gen_ai.conversation.id"] == str(state.id)
    chat = finished["chat default"]
    assert chat.attributes["gen_ai.provider.name"] == "script"
    assert chat.attributes["gen_ai.usage.input_tokens"] == 200


@pytest.mark.parametrize("scenario", load_scenarios(SCENARIOS), ids=lambda s: s.name)
async def test_offline_eval_scenarios_pass(scenario, migrated, owner_conn):
    trial = await run_scenario(scenario, migrated, live=False)
    failed = [f"{c.name}: {c.detail}" for c in trial.checks if not c.passed]
    assert trial.passed, failed


def test_report_shapes():
    from docvault_agent.evals.runner import Check, Trial

    trials = [
        Trial("a", True, [Check("x", True)], "completed", 3, 2, [], 0.01, 1.0, "ok"),
        Trial("a", False, [Check("x", False)], "failed", 5, 4, [], 0.03, 2.0, None),
    ]
    summary = summarize(trials, repeats=2)
    assert summary["pass_rate"] == 0.5 and summary["pass_all_k"] == 0
    assert "| a | 50% | ❌ | 4.0 | 3.0 | 0.0200 | 1.5 | x |" in to_markdown(summary, "live")
