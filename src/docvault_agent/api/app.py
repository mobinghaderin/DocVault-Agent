"""FastAPI application: start, follow, approve, resume and cancel agent runs."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from docvault_agent import __version__
from docvault_agent.api.schemas import (
    DecisionIn,
    EventOut,
    MemoryIn,
    MemoryOut,
    Problem,
    RunIn,
    RunListItem,
    RunOut,
)
from docvault_agent.clients import AuthError
from docvault_agent.config import Settings
from docvault_agent.runtime import InvalidRunStateError
from docvault_agent.service import AgentService
from docvault_agent.state import RunState, RunStatus
from docvault_agent.store import ConflictError, RunNotFoundError
from docvault_agent.tracing import setup_tracing

log = logging.getLogger("docvault_agent.api")
bearer = HTTPBearer(auto_error=False)
AUTH_TTL_S = 60.0
STREAM_POLL_S = 0.5


@dataclass(slots=True)
class Principal:
    tenant_id: UUID
    api_key: str


class AuthCache:
    """DocVault key -> tenant, cached briefly under a hash of the key."""

    def __init__(self, ttl_s: float) -> None:
        self.ttl = ttl_s
        self._entries: dict[str, tuple[float, UUID]] = {}

    @staticmethod
    def _k(key: str) -> str:
        return hashlib.sha256(key.encode()).hexdigest()

    def get(self, key: str) -> UUID | None:
        entry = self._entries.get(self._k(key))
        return entry[1] if entry and entry[0] > time.monotonic() else None

    def put(self, key: str, tenant_id: UUID) -> None:
        if len(self._entries) > 10_000:
            self._entries.clear()
        self._entries[self._k(key)] = (time.monotonic() + self.ttl, tenant_id)


async def principal(
    request: Request, creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]
) -> Principal:
    if creds is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing bearer DocVault API key")
    key = creds.credentials
    cache: AuthCache = request.app.state.auth_cache
    if (tenant_id := cache.get(key)) is None:
        try:
            tenant = await request.app.state.svc.docvault.me(key)
        except AuthError as exc:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, str(exc)) from exc
        tenant_id = tenant.tenant_id
        cache.put(key, tenant_id)
    return Principal(tenant_id, key)


Caller = Annotated[Principal, Depends(principal)]


def service(request: Request) -> AgentService:
    return request.app.state.svc


Svc = Annotated[AgentService, Depends(service)]


def create_app(
    settings: Settings | None = None,
    *,
    service_factory: Callable[[], Awaitable[AgentService]] | None = None,
) -> FastAPI:
    settings = settings or Settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        provider = setup_tracing(settings)
        app.state.svc = await (
            service_factory() if service_factory else AgentService.create(settings)
        )
        app.state.auth_cache = AuthCache(AUTH_TTL_S)
        try:
            yield
        finally:
            await app.state.svc.aclose()
            if provider is not None:
                provider.shutdown()

    app = FastAPI(
        title="DocVault Agent",
        version=__version__,
        description="A durable, human-supervised agent over DocVault documents.",
        lifespan=lifespan,
        responses={401: {"model": Problem}},
    )

    @app.exception_handler(RunNotFoundError)
    async def _not_found(_: Request, exc: RunNotFoundError) -> JSONResponse:
        return JSONResponse({"detail": "run not found"}, status_code=404)

    @app.exception_handler(InvalidRunStateError)
    async def _invalid(_: Request, exc: InvalidRunStateError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(ConflictError)
    async def _conflict(_: Request, exc: ConflictError) -> JSONResponse:
        return JSONResponse(
            {"detail": "the run changed while handling this request; retry"}, status_code=409
        )

    # ---- health ------------------------------------------------------------------------

    @app.get("/health", tags=["health"])
    async def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/health/ready", tags=["health"])
    async def ready(svc: Svc) -> dict:
        await svc.pool.fetchval("SELECT 1")
        return {"status": "ready", "llm": "offline (echo)" if svc.llm_offline else "online"}

    # ---- runs --------------------------------------------------------------------------

    async def _finish_or_detach(svc: AgentService, caller: Principal, state: RunState, wait: bool):
        if state.status is not RunStatus.RUNNING:
            return RunOut.of(state)
        if wait:
            return RunOut.of(await svc.runtime.drive(caller.tenant_id, state.id, caller.api_key))
        svc.drive_in_background(caller.tenant_id, state.id, caller.api_key)
        return JSONResponse(
            RunOut.of(state).model_dump(mode="json"), status_code=status.HTTP_202_ACCEPTED
        )

    @app.post(
        "/v1/runs",
        response_model=RunOut,
        status_code=status.HTTP_201_CREATED,
        responses={202: {"model": RunOut, "description": "Started; runs in the background"}},
        tags=["runs"],
    )
    async def start_run(body: RunIn, caller: Caller, svc: Svc):
        """Start a run. With `wait`, returns when it completes or pauses for approval."""
        state = await svc.runtime.start(caller.tenant_id, body.task)
        return await _finish_or_detach(svc, caller, state, body.wait)

    @app.get("/v1/runs", response_model=list[RunListItem], tags=["runs"])
    async def list_runs(caller: Caller, svc: Svc, limit: int = 50) -> list[RunListItem]:
        runs = await svc.store.list(caller.tenant_id, limit=min(max(limit, 1), 200))
        return [RunListItem(**asdict(r)) for r in runs]

    @app.get("/v1/runs/{run_id}", response_model=RunOut, tags=["runs"])
    async def get_run(run_id: UUID, caller: Caller, svc: Svc) -> RunOut:
        state, _ = await svc.store.load(caller.tenant_id, run_id)
        return RunOut.of(state)

    @app.post(
        "/v1/runs/{run_id}/approvals/{call_id}",
        response_model=RunOut,
        responses={202: {"model": RunOut}, 409: {"model": Problem}, 422: {"model": Problem}},
        tags=["runs"],
    )
    async def decide(run_id: UUID, call_id: str, body: DecisionIn, caller: Caller, svc: Svc):
        """Approve (optionally with edited arguments) or reject a pending tool call. Once
        every pending call is decided, the run continues."""
        try:
            state = await svc.runtime.decide(
                caller.tenant_id,
                run_id,
                call_id,
                approve=body.approve,
                arguments=body.arguments,
                comment=body.comment,
            )
        except ValueError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        return await _finish_or_detach(svc, caller, state, wait=False)

    @app.post("/v1/runs/{run_id}/resume", response_model=RunOut, status_code=202, tags=["runs"])
    async def resume(run_id: UUID, caller: Caller, svc: Svc):
        """Continue an interrupted run from its last checkpoint."""
        state = await svc.runtime.resume(caller.tenant_id, run_id)
        return await _finish_or_detach(svc, caller, state, wait=False)

    @app.post("/v1/runs/{run_id}/cancel", response_model=RunOut, tags=["runs"])
    async def cancel(run_id: UUID, caller: Caller, svc: Svc) -> RunOut:
        return RunOut.of(await svc.runtime.cancel(caller.tenant_id, run_id))

    @app.get("/v1/runs/{run_id}/events", response_model=list[EventOut], tags=["runs"])
    async def events(run_id: UUID, caller: Caller, svc: Svc, after: int = 0) -> list[EventOut]:
        """The run's trace: model calls, tool calls, approvals, guardrail decisions."""
        await svc.store.load(caller.tenant_id, run_id)  # 404 for other tenants' runs
        rows = await svc.store.events(caller.tenant_id, run_id, after=after)
        return [EventOut(**asdict(r)) for r in rows]

    @app.get(
        "/v1/runs/{run_id}/stream",
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {}}}},
        tags=["runs"],
    )
    async def stream(run_id: UUID, caller: Caller, svc: Svc, request: Request, after: int = 0):
        """Server-Sent Events: every event as it is recorded, until the run finishes or
        pauses for approval. Reconnect with `Last-Event-ID` (or `after`) to continue."""
        await svc.store.load(caller.tenant_id, run_id)
        last = int(request.headers.get("last-event-id", after))

        async def sse() -> AsyncIterator[str]:
            nonlocal last
            while True:
                rows = await svc.store.events(caller.tenant_id, run_id, after=last)
                for r in rows:
                    last = r.id
                    data = json.dumps(r.data, default=str)
                    yield f"id: {r.id}\nevent: {r.type}\ndata: {data}\n\n"
                state, _ = await svc.store.load(caller.tenant_id, run_id)
                if state.status is not RunStatus.RUNNING and not rows:
                    yield f"event: end\ndata: {json.dumps({'status': state.status.value})}\n\n"
                    return
                if await request.is_disconnected():
                    return
                await asyncio.sleep(STREAM_POLL_S)

        return StreamingResponse(
            sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    # ---- memory ------------------------------------------------------------------------

    @app.get("/v1/memories", response_model=list[MemoryOut], tags=["memory"])
    async def list_memories(caller: Caller, svc: Svc) -> list[MemoryOut]:
        return [MemoryOut(**asdict(m)) for m in await svc.memory.list(caller.tenant_id)]

    @app.post("/v1/memories", response_model=MemoryOut, status_code=201, tags=["memory"])
    async def add_memory(body: MemoryIn, caller: Caller, svc: Svc) -> MemoryOut:
        """Tell the agent something to keep in mind, e.g. a reporting preference."""
        written = await svc.memory.write(caller.tenant_id, body.content, body.kind)
        memory = await svc.memory.get(caller.tenant_id, written.memory_id)
        assert memory is not None
        return MemoryOut(**asdict(memory))

    @app.delete("/v1/memories/{memory_id}", status_code=204, tags=["memory"])
    async def delete_memory(memory_id: UUID, caller: Caller, svc: Svc) -> Response:
        if not await svc.memory.delete(caller.tenant_id, memory_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "memory not found")
        return Response(status_code=204)

    return app


def app_factory() -> FastAPI:
    return create_app()
