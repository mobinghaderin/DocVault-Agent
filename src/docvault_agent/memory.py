"""Long-term memory: facts, preferences and lessons kept across runs, per tenant.

Short-term memory is the run's own message history (see `state.RunState.messages`).
Long-term memory is this table. It is written deliberately, by the `remember` tool, not
by logging every conversation, and it is recalled two ways: automatically at the start
of a run (the top matches for the task go into the first message), and on demand with
the `recall` tool.

Retrieval is Postgres full-text search ranked by relevance, recency and use. Memories
are short single statements, where keyword match works well; a tenant's memory is small
(capped, least recently used evicted), so there is no need for an ANN index. Swapping in
embeddings is a change to `recall` only.

Every write passes through secret redaction, and the user can list and delete memories
through the API: memory is user data, not a model internal.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID

import asyncpg

from docvault_agent.db import tenant_transaction
from docvault_agent.guardrails import redact_secrets

MemoryKind = Literal["fact", "preference", "lesson"]


@dataclass(slots=True)
class Memory:
    id: UUID
    content: str
    kind: MemoryKind
    use_count: int
    created_at: datetime
    last_used_at: datetime
    score: float = 0.0


@dataclass(slots=True)
class WriteResult:
    memory_id: UUID
    created: bool
    redacted: list[str]


# Relevance first; among equally relevant memories, prefer recent and frequently used ones.
# Half-life of 30 days on the recency boost.
_RECALL_SQL = """
WITH q AS (SELECT websearch_to_tsquery('english', $1) AS query,
                  to_tsquery('english', $2) AS any_query)
SELECT id, content, kind, use_count, created_at, last_used_at,
       (ts_rank_cd(tsv, q.any_query, 32)
        * (1 + 0.5 * exp(-extract(epoch FROM now() - last_used_at) / 2592000.0))
        * (1 + 0.1 * ln(1 + use_count))
        + CASE WHEN tsv @@ q.query THEN 1 ELSE 0 END) AS score
  FROM memories, q
 WHERE tsv @@ q.any_query
 ORDER BY score DESC, last_used_at DESC
 LIMIT $3
"""


def _any_terms_query(text: str) -> str:
    """OR of the text's words, for recall that matches on any shared term."""
    words = [w for w in "".join(c if c.isalnum() else " " for c in text.lower()).split()]
    return " | ".join(dict.fromkeys(w for w in words if len(w) > 2))


class MemoryStore:
    def __init__(self, pool: asyncpg.Pool, *, max_per_tenant: int = 500) -> None:
        self.pool = pool
        self.max_per_tenant = max_per_tenant

    async def write(
        self,
        tenant_id: UUID,
        content: str,
        kind: MemoryKind = "fact",
        *,
        source_run_id: UUID | None = None,
    ) -> WriteResult:
        redaction = redact_secrets(content.strip())
        async with tenant_transaction(self.pool, tenant_id) as conn:
            row = await conn.fetchrow(
                """INSERT INTO memories (tenant_id, content, kind, source_run_id)
                   VALUES ($1, $2, $3, $4)
                   ON CONFLICT (tenant_id, md5(lower(btrim(content))))
                   DO UPDATE SET last_used_at = now(), use_count = memories.use_count + 1
                   RETURNING id, (xmax = 0) AS created""",
                tenant_id,
                redaction.text,
                kind,
                source_run_id,
            )
            # Evict least recently used beyond the cap.
            await conn.execute(
                """DELETE FROM memories WHERE id IN (
                       SELECT id FROM memories ORDER BY last_used_at DESC, created_at DESC
                       OFFSET $1)""",
                self.max_per_tenant,
            )
        return WriteResult(row["id"], row["created"], redaction.kinds)

    async def recall(self, tenant_id: UUID, query: str, *, k: int = 5) -> list[Memory]:
        if not (any_terms := _any_terms_query(query)):
            return []
        async with tenant_transaction(self.pool, tenant_id) as conn:
            rows = await conn.fetch(_RECALL_SQL, query, any_terms, k)
            if rows:
                await conn.execute(
                    """UPDATE memories SET use_count = use_count + 1, last_used_at = now()
                        WHERE id = ANY($1::uuid[])""",
                    [r["id"] for r in rows],
                )
        return [
            Memory(
                r["id"],
                r["content"],
                r["kind"],
                r["use_count"],
                r["created_at"],
                r["last_used_at"],
                float(r["score"]),
            )
            for r in rows
        ]

    async def list(self, tenant_id: UUID, *, limit: int = 100) -> list[Memory]:
        async with tenant_transaction(self.pool, tenant_id) as conn:
            rows = await conn.fetch(
                """SELECT id, content, kind, use_count, created_at, last_used_at FROM memories
                    ORDER BY last_used_at DESC LIMIT $1""",
                limit,
            )
        return [Memory(**dict(r)) for r in rows]

    async def get(self, tenant_id: UUID, memory_id: UUID) -> Memory | None:
        async with tenant_transaction(self.pool, tenant_id) as conn:
            row = await conn.fetchrow(
                """SELECT id, content, kind, use_count, created_at, last_used_at FROM memories
                    WHERE id = $1""",
                memory_id,
            )
        return Memory(**dict(row)) if row else None

    async def delete(self, tenant_id: UUID, memory_id: UUID) -> bool:
        async with tenant_transaction(self.pool, tenant_id) as conn:
            return (
                await conn.fetchval("DELETE FROM memories WHERE id = $1 RETURNING id", memory_id)
                is not None
            )
