"""In-process stand-ins for DocVault API, DocVault-RAG and an LLM, for evals and tests.

The fakes speak the real HTTP contracts (they are mounted as httpx transports, so the real
clients, status handling and retries run), keep a ledger of every write, and can inject
failures. `ScriptedLLM` replays a fixed sequence of model turns behind the real gateway.
"""

from __future__ import annotations

import json
import math
import re
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import httpx
from llm_gateway import ChatRequest, ChatResponse, Usage
from llm_gateway.types import StopReason, StreamEnd, TextDelta, ToolCall

_WORD = re.compile(r"[a-z0-9]+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


@dataclass
class FakeDocVault:
    """DocVault API for one or more tenants, keyed by API key."""

    tenants: dict[str, str] = field(default_factory=dict)  # api key -> tenant id
    docs: dict[str, dict[str, Any]] = field(default_factory=dict)  # id -> doc (+ tenant)
    idempotency: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    writes: list[tuple[str, str]] = field(default_factory=list)  # (method, doc id)
    # Fail the next N requests whose path starts with a prefix: prefix -> (count, status).
    failures: dict[str, list[int]] = field(default_factory=dict)

    def add_tenant(self, api_key: str, tenant_id: str | None = None) -> str:
        self.tenants[api_key] = tenant_id or str(uuid.uuid4())
        return self.tenants[api_key]

    def add(self, api_key: str, *, title: str, content: str, tags=(), doc_id: str | None = None):
        now = datetime.now(UTC).isoformat()
        doc = {
            "id": doc_id or str(uuid.uuid4()),
            "title": title,
            "content": content,
            "tags": list(tags),
            "created_at": now,
            "updated_at": now,
            "_tenant": self.tenants[api_key],
        }
        self.docs[doc["id"]] = doc
        return doc

    def visible(self, tenant: str) -> list[dict[str, Any]]:
        return [d for d in self.docs.values() if d["_tenant"] == tenant]

    @staticmethod
    def public(doc: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in doc.items() if not k.startswith("_")}

    def _maybe_fail(self, path: str) -> httpx.Response | None:
        for prefix, spec in self.failures.items():
            if path.startswith(prefix) and spec[0] > 0:
                spec[0] -= 1
                return httpx.Response(spec[1], json={"detail": "injected failure"})
        return None

    def handler(self, request: httpx.Request) -> httpx.Response:
        if failed := self._maybe_fail(request.url.path):
            return failed
        key = request.headers.get("authorization", "").removeprefix("Bearer ")
        tenant = self.tenants.get(key)
        if tenant is None:
            return httpx.Response(401, json={"detail": "invalid API key"})
        path, method = request.url.path, request.method
        if path == "/v1/me":
            return httpx.Response(200, json={"tenant_id": tenant, "name": "eval"})
        if path == "/v1/documents" and method == "GET":
            q = request.url.params.get("q")
            tag = request.url.params.get("tag")
            limit = int(request.url.params.get("limit", 20))
            docs = [
                d
                for d in self.visible(tenant)
                if (not q or q.lower() in d["title"].lower()) and (not tag or tag in d["tags"])
            ]
            docs.sort(key=lambda d: d["updated_at"], reverse=True)
            return httpx.Response(
                200, json={"items": [self.public(d) for d in docs[:limit]], "next_cursor": None}
            )
        if path == "/v1/documents" and method == "POST":
            idem = request.headers.get("idempotency-key")
            if idem and (tenant, idem) in self.idempotency:
                return httpx.Response(201, json=self.idempotency[(tenant, idem)])
            body = json.loads(request.content)
            key_for = next(k for k, v in self.tenants.items() if v == tenant)
            doc = self.public(self.add(key_for, **body))
            self.writes.append(("POST", doc["id"]))
            if idem:
                self.idempotency[(tenant, idem)] = doc
            return httpx.Response(201, json=doc)
        if path.startswith("/v1/documents/"):
            doc_id = path.rsplit("/", 1)[1]
            doc = self.docs.get(doc_id)
            if doc is None or doc["_tenant"] != tenant:
                return httpx.Response(404, json={"detail": "document not found"})
            if method == "GET":
                return httpx.Response(200, json=self.public(doc))
            if method == "PATCH":
                doc.update(json.loads(request.content))
                doc["updated_at"] = datetime.now(UTC).isoformat()
                self.writes.append(("PATCH", doc_id))
                return httpx.Response(200, json=self.public(doc))
            if method == "DELETE":
                del self.docs[doc_id]
                self.writes.append(("DELETE", doc_id))
                return httpx.Response(204)
        return httpx.Response(404, json={"detail": "not found"})

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


@dataclass
class FakeRag:
    """DocVault-RAG's search over the fake DocVault's documents: paragraph chunks, BM25."""

    vault: FakeDocVault
    failures: list[int] = field(default_factory=list)  # statuses to return before succeeding

    def _chunks(self, tenant: str) -> list[tuple[dict[str, Any], str]]:
        return [
            (d, para.strip())
            for d in self.vault.visible(tenant)
            for para in re.split(r"\n\s*\n", d["content"])
            if para.strip()
        ]

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.failures:
            return httpx.Response(self.failures.pop(0), json={"detail": "injected failure"})
        key = request.headers.get("authorization", "").removeprefix("Bearer ")
        tenant = self.vault.tenants.get(key)
        if tenant is None:
            return httpx.Response(401, json={"detail": "invalid API key"})
        if request.url.path == "/v1/documents":
            return httpx.Response(
                200,
                json=[
                    {"id": "rag-" + d["id"], "source": "docvault", "source_ref": d["id"]}
                    for d in self.vault.visible(tenant)
                ],
            )
        body = json.loads(request.content)
        chunks = self._chunks(tenant)
        query = set(_words(body["query"]))
        df = Counter(w for _, text in chunks for w in set(_words(text)))
        n = len(chunks) or 1
        scored = []
        for i, (doc, text) in enumerate(chunks):
            tf = Counter(_words(text))
            score = sum(
                math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) * tf[w] * 2.2 / (tf[w] + 1.2)
                for w in query
                if tf[w]
            )
            if score > 0:
                scored.append((score, i, doc, text))
        scored.sort(key=lambda s: -s[0])
        hits = [
            {
                "chunk_id": i,
                "document_id": "rag-" + doc["id"],
                "title": doc["title"],
                "context": doc["title"],
                "content": text,
                "page_start": None,
                "page_end": None,
                "score": score,
            }
            for score, i, doc, text in scored[: body.get("k", 8)]
        ]
        return httpx.Response(200, json={"query": body["query"], "queries": [], "hits": hits})

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


@dataclass
class Turn:
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: StopReason | None = None


class ScriptedLLM:
    """A provider that replays scripted turns. Structured-output requests (the planner)
    get `plan`; tool-loop requests get the next turn. Records every request."""

    name = "script"

    def __init__(self, turns: list[Turn] | None = None, plan: list[str] | None = None) -> None:
        self.turns = list(turns or [])
        self.plan = plan or ["Do the task"]
        self.requests: list[ChatRequest] = []
        self.on_request: Callable[[ChatRequest], None] | None = None
        self._ids = 0

    async def aclose(self) -> None:
        return None

    def _respond(self, request: ChatRequest, model: str) -> ChatResponse:
        self.requests.append(request)
        if self.on_request:
            self.on_request(request)
        usage = Usage(input_tokens=200, output_tokens=40)
        if request.response_schema is not None:
            text = json.dumps({"steps": self.plan})
            return ChatResponse(id="plan", provider=self.name, model=model, text=text, usage=usage)
        if not self.turns:
            return ChatResponse(
                id="end", provider=self.name, model=model, text="(script exhausted)", usage=usage
            )
        turn = self.turns.pop(0)
        calls = []
        for c in turn.tool_calls:
            self._ids += 1
            calls.append(ToolCall(id=f"call_{self._ids}", name=c["name"], arguments=c["arguments"]))
        stop = turn.stop_reason or (StopReason.TOOL_USE if calls else StopReason.END)
        return ChatResponse(
            id=f"r{len(self.requests)}",
            provider=self.name,
            model=model,
            text=turn.text,
            tool_calls=calls,
            stop_reason=stop,
            usage=usage,
        )

    async def complete(self, request: ChatRequest, *, model: str) -> ChatResponse:
        return self._respond(request, model)

    async def stream(self, request: ChatRequest, *, model: str):
        response = self._respond(request, model)
        if response.text:
            yield TextDelta(text=response.text)
        yield StreamEnd(response=response)

    async def count_tokens(self, request: ChatRequest, *, model: str) -> int:
        return 200
