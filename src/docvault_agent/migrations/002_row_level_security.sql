-- 002: tenant isolation enforced by Postgres, as in DocVault and DocVault-RAG.
--
-- The API connects as agent_app (NOSUPERUSER NOBYPASSRLS). Each transaction sets
-- app.tenant_id from the caller's DocVault identity and every policy filters on it, so a
-- run, its trace and its memories can never be read across tenants, even by a query that
-- forgets its WHERE clause.

GRANT USAGE ON SCHEMA public TO agent_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON runs, run_events, memories TO agent_app;
GRANT USAGE ON SEQUENCE run_events_id_seq TO agent_app;

CREATE FUNCTION current_tenant_id() RETURNS uuid
LANGUAGE sql STABLE AS $$
    SELECT nullif(current_setting('app.tenant_id', true), '')::uuid
$$;

ALTER TABLE runs       ENABLE ROW LEVEL SECURITY;
ALTER TABLE run_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE memories   ENABLE ROW LEVEL SECURITY;

CREATE POLICY tenant_isolation ON runs
    USING (tenant_id = current_tenant_id()) WITH CHECK (tenant_id = current_tenant_id());
CREATE POLICY tenant_isolation ON run_events
    USING (tenant_id = current_tenant_id()) WITH CHECK (tenant_id = current_tenant_id());
CREATE POLICY tenant_isolation ON memories
    USING (tenant_id = current_tenant_id()) WITH CHECK (tenant_id = current_tenant_id());

-- Startup recovery needs to find runs that were mid-flight when a process died, across
-- tenants, without reading their content. A SECURITY DEFINER function exposes exactly that.
CREATE FUNCTION mark_orphaned_runs_interrupted(stale_after interval) RETURNS int
LANGUAGE sql SECURITY DEFINER SET search_path = public AS $$
    WITH moved AS (
        UPDATE runs
           SET status = 'interrupted',
               state = jsonb_set(state, '{status}', '"interrupted"'),
               version = version + 1,
               updated_at = now()
         WHERE status = 'running' AND updated_at < now() - stale_after
     RETURNING 1)
    SELECT count(*)::int FROM moved
$$;
REVOKE ALL ON FUNCTION mark_orphaned_runs_interrupted(interval) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION mark_orphaned_runs_interrupted(interval) TO agent_app;
