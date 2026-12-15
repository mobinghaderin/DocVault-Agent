import uuid

import asyncpg
import pytest

from docvault_agent.db import create_pool, tenant_transaction
from docvault_agent.memory import MemoryStore
from docvault_agent.state import RunState, RunStatus
from docvault_agent.store import ConflictError, Event, RunNotFoundError, RunStore


@pytest.fixture
async def pool(owner_conn, migrated):
    pool = await create_pool(str(migrated.database_url))
    yield pool
    await pool.close()


async def test_checkpoint_round_trip_and_optimistic_concurrency(pool):
    store = RunStore(pool)
    state = RunState(tenant_id=uuid.uuid4(), task="t")
    version = await store.create(state, [Event("run_started", {"task": "t"})])
    loaded, v = await store.load(state.tenant_id, state.id)
    assert loaded == state and v == version == 1

    loaded.plan = []
    loaded.totals.steps = 3
    v2 = await store.save(loaded, v, [Event("model_call", {"step": 3})])
    assert v2 == 2
    with pytest.raises(ConflictError):  # a second writer that read version 1 loses
        await store.save(loaded, v)
    assert [e.type for e in await store.events(state.tenant_id, state.id)] == [
        "run_started",
        "model_call",
    ]


async def test_runs_are_isolated_by_row_level_security(pool, migrated):
    store = RunStore(pool)
    mine = RunState(tenant_id=uuid.uuid4(), task="secret task")
    await store.create(mine, [Event("run_started")])
    with pytest.raises(RunNotFoundError):
        await store.load(uuid.uuid4(), mine.id)
    assert await store.events(uuid.uuid4(), mine.id) == []
    assert await store.list(uuid.uuid4()) == []

    # Even a query with no WHERE clause sees nothing without a tenant set.
    conn = await asyncpg.connect(str(migrated.database_url))
    try:
        assert await conn.fetchval("SELECT count(*) FROM runs") == 0
        assert await conn.fetchval("SELECT count(*) FROM run_events") == 0
    finally:
        await conn.close()


async def test_orphaned_runs_become_interrupted(pool, owner_conn):
    store = RunStore(pool)
    stale = RunState(tenant_id=uuid.uuid4(), task="stale")
    fresh = RunState(tenant_id=stale.tenant_id, task="fresh")
    await store.create(stale)
    await store.create(fresh)
    await owner_conn.execute(
        "UPDATE runs SET updated_at = now() - interval '1 hour' WHERE id = $1", stale.id
    )
    assert await store.mark_orphans_interrupted(600) == 1
    s, version = await store.load(stale.tenant_id, stale.id)
    assert s.status is RunStatus.INTERRUPTED and version == 2
    f, _ = await store.load(fresh.tenant_id, fresh.id)
    assert f.status is RunStatus.RUNNING


async def test_memory_write_dedupes_and_redacts(pool):
    memory = MemoryStore(pool)
    tenant = uuid.uuid4()
    first = await memory.write(tenant, "Reports go in the Finance folder.", "preference")
    again = await memory.write(tenant, "  reports go in the finance folder. ", "preference")
    assert first.created and not again.created and first.memory_id == again.memory_id
    secret = await memory.write(tenant, "The admin key is dv_abcdefghijklmnopqrstuvwxyz", "fact")
    assert secret.redacted == ["docvault_key"]
    stored = {m.content for m in await memory.list(tenant)}
    assert "The admin key is [REDACTED:docvault_key]" in stored


async def test_recall_ranks_relevant_memories_and_is_tenant_scoped(pool):
    memory = MemoryStore(pool)
    tenant = uuid.uuid4()
    await memory.write(tenant, "Hotel limits changed in 2025; check the new travel policy.")
    await memory.write(tenant, "The user prefers reports as bullet points.", "preference")
    await memory.write(tenant, "Parental leave questions go to HR.")
    hits = await memory.recall(tenant, "what are the hotel limits for travel?", k=2)
    assert hits[0].content.startswith("Hotel limits")
    assert all("Parental" not in h.content for h in hits)
    assert hits[0].use_count == 0  # value read before the bump
    assert (await memory.recall(tenant, "hotel", k=1))[0].use_count == 1
    assert await memory.recall(uuid.uuid4(), "hotel limits") == []


async def test_memory_is_capped_least_recently_used_first(pool, owner_conn):
    memory = MemoryStore(pool, max_per_tenant=2)
    tenant = uuid.uuid4()
    await memory.write(tenant, "oldest fact")
    await owner_conn.execute("UPDATE memories SET last_used_at = now() - interval '1 day'")
    await memory.write(tenant, "second fact")
    await memory.write(tenant, "third fact")
    assert {m.content for m in await memory.list(tenant)} == {"second fact", "third fact"}


async def test_memory_delete(pool):
    memory = MemoryStore(pool)
    tenant = uuid.uuid4()
    w = await memory.write(tenant, "something to forget")
    assert not await memory.delete(uuid.uuid4(), w.memory_id)  # other tenant: no-op
    assert await memory.delete(tenant, w.memory_id)
    async with tenant_transaction(pool, tenant) as conn:
        assert await conn.fetchval("SELECT count(*) FROM memories") == 0
