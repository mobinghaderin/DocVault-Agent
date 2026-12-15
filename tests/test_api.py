import json

import httpx
import pytest
from asgi_lifespan import LifespanManager
from conftest import KEY, OTHER_KEY, script, tc

from docvault_agent.api.app import create_app


@pytest.fixture
async def client(make_service, migrated):
    svc_holder = {}

    async def factory():
        svc_holder["svc"] = await make_service()
        return svc_holder["svc"]

    app = create_app(migrated, service_factory=factory)
    async with LifespanManager(app) as manager:
        transport = httpx.ASGITransport(app=manager.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://agent") as http:
            http.svc = svc_holder["svc"]
            yield http


def auth(key=KEY):
    return {"Authorization": f"Bearer {key}"}


async def test_requires_a_valid_docvault_key(client):
    assert (await client.get("/v1/runs")).status_code == 401
    r = await client.get("/v1/runs", headers=auth("dv_wrong_key_000000000000000000"))
    assert r.status_code == 401


async def test_run_with_approval_over_http(client, llm, vault):
    script(
        llm,
        {"tool_calls": [tc("create_document", title="Report", content="b", tags=["report"])]},
        "Saved the report.",
    )
    r = await client.post("/v1/runs", json={"task": "Save a report", "wait": True}, headers=auth())
    assert r.status_code == 201
    run = r.json()
    assert run["status"] == "waiting_approval"
    [approval] = run["approvals"]
    assert approval["tool"] == "create_document" and approval["risk"] == "write"

    r = await client.post(
        f"/v1/runs/{run['id']}/approvals/{approval['call_id']}",
        json={"approve": True},
        headers=auth(),
    )
    assert r.status_code == 202  # continues in the background
    await client.svc.wait_idle()
    run = (await client.get(f"/v1/runs/{run['id']}", headers=auth())).json()
    assert run["status"] == "completed" and run["answer"] == "Saved the report."
    assert len(vault.writes) == 1

    events = (await client.get(f"/v1/runs/{run['id']}/events", headers=auth())).json()
    types = [e["type"] for e in events]
    assert "approval_requested" in types and types[-1] == "run_completed"
    after = events[-2]["id"]
    tail = (await client.get(f"/v1/runs/{run['id']}/events?after={after}", headers=auth())).json()
    assert [e["type"] for e in tail] == ["run_completed"]

    listed = (await client.get("/v1/runs", headers=auth())).json()
    assert [x["id"] for x in listed] == [run["id"]]


async def test_background_run_and_sse_stream(client, llm):
    script(llm, {"tool_calls": [tc("search_documents", query="x", k=2)]}, "done")
    r = await client.post("/v1/runs", json={"task": "Find x"}, headers=auth())
    assert r.status_code == 202 and r.json()["status"] == "running"
    run_id = r.json()["id"]
    await client.svc.wait_idle()
    async with client.stream("GET", f"/v1/runs/{run_id}/stream", headers=auth()) as stream:
        body = "".join([chunk async for chunk in stream.aiter_text()])
    events = [
        line.removeprefix("event: ") for line in body.splitlines() if line.startswith("event: ")
    ]
    assert events[0] == "run_started" and events[-2:] == ["run_completed", "end"]
    assert '"status": "completed"' in body.strip().splitlines()[-1]


async def test_other_tenants_get_404(client, llm):
    script(llm, "done")
    run = (
        await client.post("/v1/runs", json={"task": "mine", "wait": True}, headers=auth())
    ).json()
    other = auth(OTHER_KEY)
    assert (await client.get(f"/v1/runs/{run['id']}", headers=other)).status_code == 404
    assert (await client.get(f"/v1/runs/{run['id']}/events", headers=other)).status_code == 404
    assert (await client.post(f"/v1/runs/{run['id']}/cancel", headers=other)).status_code == 404


async def test_invalid_transitions_are_409_and_bad_edits_422(client, llm):
    script(llm, {"tool_calls": [tc("create_document", title="R", content="b", tags=[])]})
    run = (
        await client.post("/v1/runs", json={"task": "save", "wait": True}, headers=auth())
    ).json()
    call_id = run["approvals"][0]["call_id"]
    assert (await client.post(f"/v1/runs/{run['id']}/resume", headers=auth())).status_code == 409
    bad = {"approve": True, "arguments": {"title": "x"}}
    r = await client.post(f"/v1/runs/{run['id']}/approvals/{call_id}", json=bad, headers=auth())
    assert r.status_code == 422 and "content" in r.json()["detail"]
    r = await client.post(f"/v1/runs/{run['id']}/cancel", headers=auth())
    assert r.json()["status"] == "cancelled"
    r = await client.post(
        f"/v1/runs/{run['id']}/approvals/{call_id}", json={"approve": True}, headers=auth()
    )
    assert r.status_code == 409


async def test_memory_endpoints(client):
    r = await client.post(
        "/v1/memories", json={"content": "Tag reports with q3-audit"}, headers=auth()
    )
    assert r.status_code == 201 and r.json()["kind"] == "preference"
    memory_id = r.json()["id"]
    listed = (await client.get("/v1/memories", headers=auth())).json()
    assert [m["content"] for m in listed] == ["Tag reports with q3-audit"]
    assert (await client.get("/v1/memories", headers=auth(OTHER_KEY))).json() == []
    assert (
        await client.delete(f"/v1/memories/{memory_id}", headers=auth(OTHER_KEY))
    ).status_code == 404
    assert (await client.delete(f"/v1/memories/{memory_id}", headers=auth())).status_code == 204


async def test_health(client):
    assert (await client.get("/health")).json()["status"] == "ok"
    ready = (await client.get("/health/ready")).json()
    assert ready == {"status": "ready", "llm": "online"}
    assert json.dumps(ready)
