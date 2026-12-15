"""OpenTelemetry tracing, following the GenAI semantic conventions.

Span shape for one run (names and attributes per the OpenTelemetry `gen_ai.*` conventions,
so Jaeger, Grafana Tempo, Langfuse, Phoenix or Datadog render it as an agent trace):

    invoke_agent docvault-agent          gen_ai.conversation.id = run id
    ├── chat claude-opus-5-5            tokens, cost, finish reason, fallbacks
    ├── execute_tool search_documents    call id, risk, attempts, error
    ├── execute_tool delegate_research
    │   └── invoke_agent researcher      the sub-agent's own steps nest here
    └── chat claude-opus-5-5

Prompt and document text is not put on spans: traces often live in a less protected
system than the data. The run's event log (Postgres, tenant-isolated) keeps the detail.
"""

from __future__ import annotations

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter

from docvault_agent.config import Settings

TRACER_NAME = "docvault_agent"

# gen_ai.* attribute names (OpenTelemetry semantic conventions, GenAI).
OPERATION = "gen_ai.operation.name"
PROVIDER = "gen_ai.provider.name"
AGENT_NAME = "gen_ai.agent.name"
AGENT_ID = "gen_ai.agent.id"
CONVERSATION_ID = "gen_ai.conversation.id"
REQUEST_MODEL = "gen_ai.request.model"
RESPONSE_MODEL = "gen_ai.response.model"
RESPONSE_ID = "gen_ai.response.id"
FINISH_REASONS = "gen_ai.response.finish_reasons"
INPUT_TOKENS = "gen_ai.usage.input_tokens"
OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
CACHE_READ_TOKENS = "gen_ai.usage.cache_read.input_tokens"
TOOL_NAME = "gen_ai.tool.name"
TOOL_CALL_ID = "gen_ai.tool.call.id"
TOOL_TYPE = "gen_ai.tool.type"


def setup_tracing(
    settings: Settings, exporter: SpanExporter | None = None
) -> TracerProvider | None:
    """Install a tracer provider when there is somewhere to send spans."""
    if exporter is None and not settings.otel_exporter_otlp_endpoint:
        return None
    if exporter is None:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        endpoint = settings.otel_exporter_otlp_endpoint.rstrip("/") + "/v1/traces"
        exporter = OTLPSpanExporter(endpoint=endpoint)
    provider = TracerProvider(
        resource=Resource.create({"service.name": settings.otel_service_name})
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return provider


def tracer() -> trace.Tracer:
    return trace.get_tracer(TRACER_NAME)
