"""Settings, read from environment variables (or a local `.env`).

LLM provider keys and routes are read by LLM Gateway's own settings (ANTHROPIC_API_KEY,
OPENAI_API_KEY, ROUTES, ...), so there is one place to configure models for every project.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field, PostgresDsn, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # The API connects as a role without BYPASSRLS; migrations run as the owner.
    database_url: PostgresDsn = PostgresDsn(
        "postgresql://agent_app:agent_app@localhost:5434/docvault_agent"
    )
    migration_database_url: PostgresDsn = PostgresDsn(
        "postgresql://agent:agent@localhost:5434/docvault_agent"
    )

    # Project 1: identity provider and system of record. Project 4: hybrid search.
    docvault_url: str = "http://localhost:8000"
    rag_url: str = "http://localhost:8090"
    http_timeout_s: float = 30.0

    # LLM Gateway routes.
    agent_route: str = "default"
    planner_route: str = "default"
    subagent_route: str = "fast"
    max_output_tokens: int = 4096

    # Per-run limits. A run that hits one stops with status `failed` and a reason.
    max_steps: int = 24
    max_tool_calls: int = 60
    max_cost_usd: float = 1.00
    max_wall_time_s: float = 600.0
    subagent_max_steps: int = 8

    # Error recovery.
    reflect_after_errors: int = 3
    fail_after_errors: int = 6
    repeat_call_limit: int = 2

    # Human-in-the-loop. Destructive tools always need approval; these write tools may be
    # auto-approved per deployment. Comma-separated tool names.
    auto_approve_tools: Annotated[list[str], NoDecode] = Field(default_factory=list)

    # Long-term memory.
    memory_recall_k: int = 5
    memory_max_per_tenant: int = 500

    # Tracing: OTLP/HTTP endpoint such as http://localhost:4318. Unset = no export.
    otel_exporter_otlp_endpoint: str | None = None
    otel_service_name: str = "docvault-agent"

    log_level: str = "INFO"

    @field_validator("auto_approve_tools", mode="before")
    @classmethod
    def _split(cls, value: object) -> object:
        if isinstance(value, str):
            return [v.strip() for v in value.split(",") if v.strip()]
        return value
