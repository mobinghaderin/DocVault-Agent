"""Fixtures. Persistence tests run against a real Postgres, because checkpoints, optimistic
concurrency, row-level security and full-text recall are database behaviour a mock would
not test. Point TEST_DATABASE_URL / TEST_MIGRATION_DATABASE_URL at a throwaway database.

Everything else is offline: DocVault and DocVault-RAG are in-process fakes behind the real
HTTP clients, and the model is a scripted provider behind the real LLM Gateway.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import asyncpg
import pytest
from llm_gateway import Gateway
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from docvault_agent.config import Settings
from docvault_agent.evals.fakes import FakeDocVault, FakeRag, ScriptedLLM, Turn
from docvault_agent.migrate import migrate
from docvault_agent.service import AgentService

KEY = "dv_test_key_a_0000000000000000000000"
OTHER_KEY = "dv_test_key_b_0000000000000000000000"

SPANS = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(SPANS))
trace.set_tracer_provider(_provider)


def make_settings(**overrides) -> Settings:
    base = dict(
        database_url=os.environ.get(
            "TEST_DATABASE_URL",
            "postgresql://agent_app:agent_app@localhost:5434/docvault_agent_test",
        ),
        migration_database_url=os.environ.get(
            "TEST_MIGRATION_DATABASE_URL",
            "postgresql://agent:agent@localhost:5434/docvault_agent_test",
        ),
        docvault_url="http://docvault",
        rag_url="http://rag",
    )
    return Settings(**(base | overrides))


def tc(name: str, **arguments) -> dict:
    return {"name": name, "arguments": arguments}


@pytest.fixture(scope="session")
async def migrated() -> Settings:
    settings = make_settings()
    await migrate(settings)
    return settings


@pytest.fixture
async def owner_conn(migrated):
    """Owner connection (not subject to RLS). Empties the tables for each test."""
    conn = await asyncpg.connect(str(migrated.migration_database_url))
    await conn.execute("TRUNCATE runs, run_events, memories CASCADE")
    yield conn
    await conn.close()


@pytest.fixture
def vault() -> FakeDocVault:
    v = FakeDocVault()
    v.add_tenant(KEY)
    v.add_tenant(OTHER_KEY)
    return v


@pytest.fixture
def rag(vault) -> FakeRag:
    return FakeRag(vault)


@pytest.fixture
def llm() -> ScriptedLLM:
    return ScriptedLLM()


def script(llm: ScriptedLLM, *turns: dict | str) -> None:
    """Queue model turns: a string is a final answer, a dict is {text?, tool_calls?}."""
    for t in turns:
        llm.turns.append(Turn(text=t) if isinstance(t, str) else Turn(**t))


@pytest.fixture
async def make_service(owner_conn, migrated, vault, rag, llm) -> Callable:
    created: list[AgentService] = []

    async def factory(**overrides) -> AgentService:
        settings = make_settings(**overrides) if overrides else migrated
        gateway = Gateway({"script": llm}, {"default": ["script:big"], "fast": ["script:small"]})
        svc = await AgentService.create(
            settings,
            gateway=gateway,
            docvault_transport=vault.transport(),
            rag_transport=rag.transport(),
        )
        created.append(svc)
        return svc

    yield factory
    for svc in created:
        await svc.aclose()


@pytest.fixture
def spans() -> InMemorySpanExporter:
    SPANS.clear()
    return SPANS
