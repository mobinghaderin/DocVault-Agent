"""Wiring: database pool, stores, clients, gateway and runtime, plus background drivers.

Runs are driven by asyncio tasks in the API process. Each task holds the caller's key in
memory only for as long as it drives the run. On shutdown the tasks are cancelled and
their runs marked `interrupted`; on startup, runs left `running` by a process that died
without shutting down are marked `interrupted` too. Either way the owner resumes them.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from uuid import UUID

import asyncpg
import httpx
from llm_gateway import Gateway
from llm_gateway.api.app import build_gateway
from llm_gateway.config import Settings as GatewaySettings

from docvault_agent.clients import DocVaultClient, RagClient
from docvault_agent.config import Settings
from docvault_agent.db import create_pool
from docvault_agent.memory import MemoryStore
from docvault_agent.runtime import AgentRuntime
from docvault_agent.state import RunStatus
from docvault_agent.store import ConflictError, Event, RunStore

log = logging.getLogger(__name__)


@dataclass(slots=True)
class AgentService:
    settings: Settings
    pool: asyncpg.Pool
    gateway: Gateway
    store: RunStore
    memory: MemoryStore
    docvault: DocVaultClient
    rag: RagClient
    runtime: AgentRuntime
    _owns_gateway: bool = True
    _drivers: dict[UUID, tuple[UUID, asyncio.Task]] = field(default_factory=dict)

    @classmethod
    async def create(
        cls,
        settings: Settings,
        *,
        gateway: Gateway | None = None,
        docvault_transport: httpx.AsyncBaseTransport | None = None,
        rag_transport: httpx.AsyncBaseTransport | None = None,
    ) -> AgentService:
        pool = await create_pool(str(settings.database_url))
        owns_gateway = gateway is None
        gateway = gateway or build_gateway(GatewaySettings())
        store = RunStore(pool)
        memory = MemoryStore(pool, max_per_tenant=settings.memory_max_per_tenant)
        docvault = DocVaultClient(
            settings.docvault_url, timeout=settings.http_timeout_s, transport=docvault_transport
        )
        rag = RagClient(settings.rag_url, timeout=settings.http_timeout_s, transport=rag_transport)
        runtime = AgentRuntime(
            settings, gateway=gateway, store=store, memory=memory, docvault=docvault, rag=rag
        )
        service = cls(settings, pool, gateway, store, memory, docvault, rag, runtime, owns_gateway)
        recovered = await store.mark_orphans_interrupted(settings.max_wall_time_s + 60)
        if recovered:
            log.warning("marked %d orphaned run(s) as interrupted", recovered)
        return service

    @property
    def llm_offline(self) -> bool:
        return all(name == "echo" for name in self.gateway.providers)

    # ---- background drivers ------------------------------------------------------------

    def drive_in_background(self, tenant_id: UUID, run_id: UUID, api_key: str) -> None:
        existing = self._drivers.get(run_id)
        if existing and not existing[1].done():
            return
        task = asyncio.create_task(self._drive(tenant_id, run_id, api_key), name=f"run-{run_id}")
        self._drivers[run_id] = (tenant_id, task)
        task.add_done_callback(lambda done: self._forget(run_id, done))

    def _forget(self, run_id: UUID, task: asyncio.Task) -> None:
        if (entry := self._drivers.get(run_id)) and entry[1] is task:
            del self._drivers[run_id]

    async def _drive(self, tenant_id: UUID, run_id: UUID, api_key: str) -> None:
        try:
            await self.runtime.drive(tenant_id, run_id, api_key)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("driver for run %s crashed", run_id)
            await self._interrupt(tenant_id, run_id, "internal error; resume to retry")

    async def _interrupt(self, tenant_id: UUID, run_id: UUID, reason: str) -> None:
        for _ in range(3):
            state, version = await self.store.load(tenant_id, run_id)
            if state.status is not RunStatus.RUNNING:
                return
            state.status, state.error = RunStatus.INTERRUPTED, reason
            try:
                await self.store.save(state, version, [Event("run_interrupted", {"error": reason})])
                return
            except ConflictError:
                continue

    async def wait_idle(self) -> None:
        """Wait for every background driver (tests, CLI)."""
        while self._drivers:
            await asyncio.gather(*(t for _, t in list(self._drivers.values())))

    async def aclose(self) -> None:
        drivers = list(self._drivers.items())
        for _, (_, task) in drivers:
            task.cancel()
        await asyncio.gather(*(task for _, (_, task) in drivers), return_exceptions=True)
        for run_id, (tenant_id, _) in drivers:
            await self._interrupt(tenant_id, run_id, "service shut down while the run was active")
        await self.docvault.aclose()
        await self.rag.aclose()
        if self._owns_gateway:
            await self.gateway.aclose()
        await self.pool.close()
