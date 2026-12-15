"""Postgres persistence for runs, their event log, and checkpoints.

A checkpoint and the events that explain it are written in one transaction, so the trace
never describes a step the checkpoint does not contain (or the other way round). Writes
use optimistic concurrency: `save` names the version it read and fails with
`ConflictError` if someone else (a second worker, an approval request) wrote first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID

import asyncpg

from docvault_agent.db import tenant_transaction
from docvault_agent.state import RunState, RunStatus


class ConflictError(Exception):
    """The run changed since it was loaded."""


class RunNotFoundError(Exception):
    pass


@dataclass(slots=True)
class Event:
    type: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StoredEvent:
    id: int
    type: str
    data: dict[str, Any]
    created_at: datetime


@dataclass(slots=True)
class RunSummary:
    id: UUID
    task: str
    status: RunStatus
    created_at: datetime
    updated_at: datetime


class RunStore:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self.pool = pool

    async def create(self, state: RunState, events: list[Event] | None = None) -> int:
        async with tenant_transaction(self.pool, state.tenant_id) as conn:
            await conn.execute(
                """INSERT INTO runs (id, tenant_id, parent_id, task, status, state)
                   VALUES ($1, $2, $3, $4, $5, $6)""",
                state.id,
                state.tenant_id,
                state.parent_id,
                state.task,
                state.status.value,
                state.snapshot(),
            )
            await self._append(conn, state, events)
        return 1  # the initial version

    async def load(self, tenant_id: UUID, run_id: UUID) -> tuple[RunState, int]:
        async with tenant_transaction(self.pool, tenant_id) as conn:
            row = await conn.fetchrow("SELECT state, version FROM runs WHERE id = $1", run_id)
        if row is None:
            raise RunNotFoundError(str(run_id))
        return RunState.model_validate(row["state"]), row["version"]

    async def save(self, state: RunState, version: int, events: list[Event] | None = None) -> int:
        """Write a checkpoint if the stored version is still `version`; return the new one."""
        async with tenant_transaction(self.pool, state.tenant_id) as conn:
            new_version = await conn.fetchval(
                """UPDATE runs SET state = $3, status = $4, version = version + 1,
                                  updated_at = now()
                    WHERE id = $1 AND version = $2
                RETURNING version""",
                state.id,
                version,
                state.snapshot(),
                state.status.value,
            )
            if new_version is None:
                raise ConflictError(f"run {state.id} changed since version {version}")
            await self._append(conn, state, events)
        return new_version

    async def append(self, state: RunState, events: list[Event]) -> None:
        """Trace-only events (no state change), e.g. guardrail warnings during a step."""
        async with tenant_transaction(self.pool, state.tenant_id) as conn:
            await self._append(conn, state, events)

    @staticmethod
    async def _append(
        conn: asyncpg.Connection, state: RunState, events: list[Event] | None
    ) -> None:
        if events:
            await conn.executemany(
                "INSERT INTO run_events (tenant_id, run_id, type, data) VALUES ($1, $2, $3, $4)",
                [(state.tenant_id, state.id, e.type, e.data) for e in events],
            )

    async def events(
        self, tenant_id: UUID, run_id: UUID, *, after: int = 0, limit: int = 500
    ) -> list[StoredEvent]:
        async with tenant_transaction(self.pool, tenant_id) as conn:
            rows = await conn.fetch(
                """SELECT id, type, data, created_at FROM run_events
                    WHERE run_id = $1 AND id > $2 ORDER BY id LIMIT $3""",
                run_id,
                after,
                limit,
            )
        return [StoredEvent(r["id"], r["type"], r["data"], r["created_at"]) for r in rows]

    async def list(self, tenant_id: UUID, *, limit: int = 50) -> list[RunSummary]:
        async with tenant_transaction(self.pool, tenant_id) as conn:
            rows = await conn.fetch(
                """SELECT id, task, status, created_at, updated_at FROM runs
                    WHERE parent_id IS NULL ORDER BY created_at DESC LIMIT $1""",
                limit,
            )
        return [
            RunSummary(r["id"], r["task"], RunStatus(r["status"]), r["created_at"], r["updated_at"])
            for r in rows
        ]

    async def mark_orphans_interrupted(self, stale_after_s: float) -> int:
        """Runs left `running` by a dead process become `interrupted` (resumable)."""
        async with self.pool.acquire() as conn:
            return await conn.fetchval(
                "SELECT mark_orphaned_runs_interrupted(make_interval(secs => $1))",
                stale_after_s,
            )
