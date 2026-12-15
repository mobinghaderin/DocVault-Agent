-- 001: runs (current checkpoint), the run event log, and long-term memory.

-- One row per agent run. `state` is the latest checkpoint: everything needed to resume
-- the run after a crash, a deploy or a human approval that arrives hours later.
-- `version` implements optimistic concurrency: a writer must name the version it read.
CREATE TABLE runs (
    id           uuid PRIMARY KEY,
    tenant_id    uuid NOT NULL,
    parent_id    uuid REFERENCES runs (id) ON DELETE CASCADE,
    task         text NOT NULL,
    status       text NOT NULL CHECK (status IN (
                     'running', 'waiting_approval', 'interrupted',
                     'completed', 'failed', 'cancelled')),
    version      int NOT NULL DEFAULT 1,
    state        jsonb NOT NULL,
    created_at   timestamptz NOT NULL DEFAULT now(),
    updated_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX runs_tenant_created ON runs (tenant_id, created_at DESC);
CREATE INDEX runs_status ON runs (status) WHERE status IN ('running', 'waiting_approval');

-- Append-only trace of everything a run did: model calls, tool calls, approvals,
-- guardrail decisions. Powers the SSE stream, the audit trail and offline evals.
CREATE TABLE run_events (
    id          bigserial PRIMARY KEY,
    tenant_id   uuid NOT NULL,
    run_id      uuid NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
    type        text NOT NULL,
    data        jsonb NOT NULL DEFAULT '{}',
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX run_events_run ON run_events (run_id, id);

-- Long-term memory: short facts the agent chose to keep across runs, per tenant.
-- Retrieval is Postgres full-text search weighted by recency and use.
CREATE TABLE memories (
    id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id      uuid NOT NULL,
    content        text NOT NULL CHECK (length(content) BETWEEN 1 AND 1000),
    kind           text NOT NULL CHECK (kind IN ('fact', 'preference', 'lesson')),
    source_run_id  uuid REFERENCES runs (id) ON DELETE SET NULL,
    use_count      int NOT NULL DEFAULT 0,
    created_at     timestamptz NOT NULL DEFAULT now(),
    last_used_at   timestamptz NOT NULL DEFAULT now(),
    tsv            tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);
CREATE INDEX memories_tsv ON memories USING gin (tsv);
-- The same fact stated twice is stored once.
CREATE UNIQUE INDEX memories_dedup ON memories (tenant_id, md5(lower(btrim(content))));
