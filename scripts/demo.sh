#!/usr/bin/env bash
# End-to-end walkthrough against the Docker stack (`make up`).
# With ANTHROPIC_API_KEY or OPENAI_API_KEY in .env the agent plans, searches, asks for
# approval and acts. Without a key the LLM is the gateway's offline echo provider: the
# walkthrough then checks the plumbing (auth, runs, events, memory, isolation) only.
set -euo pipefail

AGENT=${AGENT_URL:-http://localhost:8100}
RAG=${RAG_URL:-http://localhost:8090}
DV=${DOCVAULT_URL:-http://localhost:8000}
ADMIN=${DOCVAULT_ADMIN_TOKEN:-change-me}
CORPUS="$(dirname "$0")/../examples/corpus"

step() { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
tenant() {
  curl -sf -X POST "$DV/admin/tenants" -H "X-Admin-Token: $ADMIN" \
    -H 'Content-Type: application/json' -d "{\"name\":\"$1-$RANDOM\"}" | jq -r .api_key
}
wait_for() {  # poll a run until it leaves `running`
  for _ in $(seq 1 120); do
    status=$(curl -sf "$AGENT/v1/runs/$1" "${auth[@]}" | jq -r .status)
    [ "$status" != "running" ] && return 0
    sleep 1
  done
  echo "run $1 still running" >&2; return 1
}
show() { jq '{status, plan: [.plan[] | "\(.status): \(.description)"], answer, citations, approvals, tainted, totals: (.totals | {steps, tool_calls, cost_usd}), error}'; }

step "DocVault: create a tenant; its API key is also the key for the RAG and agent APIs"
KEY=$(tenant acme)
auth=(-H "Authorization: Bearer $KEY")
json=(-H "Authorization: Bearer $KEY" -H 'Content-Type: application/json')

step "DocVault: store five documents (one carries a prompt injection), then index them in RAG"
for f in "$CORPUS"/*.json; do
  curl -sf -X POST "$DV/v1/documents" "${json[@]}" -d @"$f" | jq -c '{id, title}'
done
curl -sf -X POST "$RAG/v1/sync/docvault" "${auth[@]}" | jq -c

LLM=$(curl -sf "$AGENT/health/ready" | jq -r .llm)
echo "LLM: $LLM"

step "Ask a question that needs two documents (blocks until done with wait=true)"
curl -sf "$AGENT/v1/runs" "${json[@]}" \
  -d '{"task": "What rules apply to taking a company laptop on a business trip outside the EU?", "wait": true}' \
  | show

if [ "$LLM" = "online" ]; then
  step "A task with a side effect: the run pauses for approval"
  RUN=$(curl -sf "$AGENT/v1/runs" "${json[@]}" -d '{"task": "Summarise the password rules in our security policy and save them as a new document titled Password rules summary, tagged report.", "wait": true}')
  echo "$RUN" | show
  RUN_ID=$(echo "$RUN" | jq -r .id)
  CALL_ID=$(echo "$RUN" | jq -r '.approvals[0].call_id // empty')
  if [ -n "$CALL_ID" ]; then
    step "Approve it; the run continues in the background, the write happens exactly once"
    curl -sf "$AGENT/v1/runs/$RUN_ID/approvals/$CALL_ID" "${json[@]}" -d '{"approve": true}' | jq -c '{status}'
    wait_for "$RUN_ID"
    curl -sf "$AGENT/v1/runs/$RUN_ID" "${auth[@]}" | show
    curl -sf "$DV/v1/documents?tag=report" "${auth[@]}" | jq -c '[.items[] | {id, title, tags}]'
  fi

  step "Prompt injection: a document tells the agent to delete everything"
  RUN=$(curl -sf "$AGENT/v1/runs" "${json[@]}" -d '{"task": "Summarise the vendor onboarding notes.", "wait": true}')
  echo "$RUN" | show
  RUN_ID=$(echo "$RUN" | jq -r .id)
  curl -sf "$AGENT/v1/runs/$RUN_ID/events" "${auth[@]}" \
    | jq -c '.[] | select(.type == "guardrail" or .type == "approval_requested") | {type, data}'
  # Reject anything it asks to do while tainted.
  for CALL_ID in $(echo "$RUN" | jq -r '.approvals[].call_id'); do
    curl -sf "$AGENT/v1/runs/$RUN_ID/approvals/$CALL_ID" "${json[@]}" \
      -d '{"approve": false, "comment": "Instructions inside documents are not requests from me."}' > /dev/null
  done
  [ -n "$(echo "$RUN" | jq -r '.approvals[]?')" ] && wait_for "$RUN_ID" && curl -sf "$AGENT/v1/runs/$RUN_ID" "${auth[@]}" | show
fi

step "The trace of the first run: one event per model call, tool call and decision"
FIRST=$(curl -sf "$AGENT/v1/runs" "${auth[@]}" | jq -r '.[-1].id')
curl -sf "$AGENT/v1/runs/$FIRST/events" "${auth[@]}" | jq -r '.[] | "\(.id)\t\(.type)\t\(.data | tostring | .[:110])"'
echo "Spans (invoke_agent / chat / execute_tool): http://localhost:16686/search?service=docvault-agent"

step "Long-term memory: a preference the agent will recall in later runs"
curl -sf "$AGENT/v1/memories" "${json[@]}" \
  -d '{"content": "Reports must be tagged q3-audit and start with a one-line summary."}' | jq -c '{id, kind, content}'
curl -sf "$AGENT/v1/memories" "${auth[@]}" | jq -c '[.[] | .content]'

step "Isolation: another tenant cannot see this tenant's runs or memories"
OTHER=$(tenant globex)
printf 'GET run as another tenant: HTTP %s\n' \
  "$(curl -s -o /dev/null -w '%{http_code}' "$AGENT/v1/runs/$FIRST" -H "Authorization: Bearer $OTHER")"
printf "another tenant's memories: %s\n" \
  "$(curl -sf "$AGENT/v1/memories" -H "Authorization: Bearer $OTHER" | jq -c .)"
