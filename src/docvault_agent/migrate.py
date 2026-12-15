"""Forward-only SQL migration runner (same approach as DocVault and DocVault-RAG).

Applies `migrations/*.sql` in filename order, once each, as the schema owner, and makes
sure the application role exists without BYPASSRLS.
"""

from __future__ import annotations

import asyncio
from importlib.resources import files

import asyncpg

from docvault_agent.config import Settings

APP_ROLE = "agent_app"


async def ensure_app_role(conn: asyncpg.Connection, password: str) -> None:
    exists = await conn.fetchval("SELECT 1 FROM pg_roles WHERE rolname = $1", APP_ROLE)
    verb = "ALTER" if exists else "CREATE"
    quoted = await conn.fetchval("SELECT quote_literal($1)", password)
    await conn.execute(
        f"{verb} ROLE {APP_ROLE} WITH LOGIN NOSUPERUSER NOBYPASSRLS PASSWORD {quoted}"
    )


def _migrations() -> list[tuple[str, str]]:
    folder = files("docvault_agent") / "migrations"
    paths = sorted((p for p in folder.iterdir() if p.name.endswith(".sql")), key=lambda p: p.name)
    return [(p.name, p.read_text()) for p in paths]


async def migrate(settings: Settings | None = None) -> list[str]:
    settings = settings or Settings()
    app_password = settings.database_url.hosts()[0]["password"] or ""
    conn = await asyncpg.connect(str(settings.migration_database_url))
    applied: list[str] = []
    try:
        await ensure_app_role(conn, app_password)
        await conn.execute(
            """CREATE TABLE IF NOT EXISTS schema_migrations (
                   filename   text PRIMARY KEY,
                   applied_at timestamptz NOT NULL DEFAULT now())"""
        )
        done = {r["filename"] for r in await conn.fetch("SELECT filename FROM schema_migrations")}
        for name, sql in _migrations():
            if name in done:
                continue
            async with conn.transaction():
                await conn.execute(sql)
                await conn.execute("INSERT INTO schema_migrations (filename) VALUES ($1)", name)
            applied.append(name)
    finally:
        await conn.close()
    return applied


def main() -> None:
    applied = asyncio.run(migrate())
    print("Applied:", ", ".join(applied) if applied else "nothing (already up to date)")
