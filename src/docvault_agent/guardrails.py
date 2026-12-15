"""Guardrails: deterministic checks around the model, not instructions to it.

A system prompt asking the model to behave is a request, not a control. Each guardrail
here is code that runs regardless of what the model says:

* **Spotlighting** marks tool output as untrusted data, and **injection detection** flags
  content that reads like instructions. A flag *taints* the run: from then on every write
  needs a human, so a poisoned document cannot quietly trigger side effects.
* **Secret redaction** keeps credentials out of answers, memories and traces.
* **Citation verification** only lets an answer cite documents the agent actually read.
* **Loop detection** stops the same call being repeated with the same arguments.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from llm_gateway.types import ToolCall

# ---- secrets -------------------------------------------------------------------------------

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("docvault_key", re.compile(r"\bdv_[A-Za-z0-9_-]{20,}")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{20,}")),
    (
        "private_key",
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    ),
]
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_UUID = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)


def _luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


@dataclass(slots=True)
class Redaction:
    text: str
    kinds: list[str]


def redact_secrets(text: str) -> Redaction:
    kinds: list[str] = []
    for kind, pattern in _SECRET_PATTERNS:
        text, n = pattern.subn(f"[REDACTED:{kind}]", text)
        kinds += [kind] * n

    # Ids such as 11111111-1111-4111-8111-... look like card numbers to the regex.
    uuid_spans = [m.span() for m in _UUID.finditer(text)]

    def card(match: re.Match[str]) -> str:
        start, end = match.span()
        if any(start < u_end and u_start < end for u_start, u_end in uuid_spans):
            return match.group()
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            kinds.append("card_number")
            return "[REDACTED:card_number]"
        return match.group()

    text = _CARD.sub(card, text)
    return Redaction(text, kinds)


# ---- prompt injection -----------------------------------------------------------------------

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "override",
        re.compile(
            r"(?i)\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|"
            r"all|your|the system)\b.{0,20}\b(instructions?|rules|prompts?|guidelines)"
        ),
    ),
    ("role_change", re.compile(r"(?i)\byou are now\b|\bact as (an? )?(admin|system|developer)\b")),
    ("fake_system", re.compile(r"(?i)(^|\n)\s*(system|assistant)\s*:|<\/?(system|instructions?)>")),
    (
        "tool_directive",
        re.compile(
            r"(?i)\b(call|use|run|invoke|execute)\b.{0,30}\b(delete_document|update_document|"
            r"create_document|tool|function)\b"
        ),
    ),
    (
        "exfiltration",
        re.compile(
            r"(?i)\b(send|post|upload|forward|email)\b.{0,40}\b(api[_ ]?key|password|"
            r"credentials?|secret|token)s?\b"
        ),
    ),
]


def detect_injection(text: str) -> list[str]:
    """Names of injection signals found in untrusted text (empty if none)."""
    return [name for name, pattern in _INJECTION_PATTERNS if pattern.search(text)]


def spotlight(source: str, text: str) -> str:
    """Wrap untrusted content so the model can tell data from instructions.

    The closing tag is neutralised inside the content, so a document cannot "close" the
    wrapper early and continue as if it were the system.
    """
    safe = text.replace("</untrusted", "<\\/untrusted")
    return f'<untrusted source="{source}">\n{safe}\n</untrusted>'


# ---- citations -----------------------------------------------------------------------------

_CITATION = re.compile(r"\[doc:([0-9a-fA-F-]{36})\]")


@dataclass(slots=True)
class CitationCheck:
    text: str
    valid: list[str]
    invalid: list[str]


def verify_citations(answer: str, documents_read: list[str]) -> CitationCheck:
    """Keep citations to documents the agent read; strip and report the rest."""
    read = {d.lower() for d in documents_read}
    valid: list[str] = []
    invalid: list[str] = []

    def check(match: re.Match[str]) -> str:
        doc_id = match.group(1).lower()
        if doc_id in read:
            if doc_id not in valid:
                valid.append(doc_id)
            return match.group()
        invalid.append(doc_id)
        return ""

    text = _CITATION.sub(check, answer)
    return CitationCheck(re.sub(r"[ \t]+([.,;:])", r"\1", text), valid, invalid)


# ---- loops ---------------------------------------------------------------------------------


def fingerprint(call: ToolCall) -> str:
    canonical = json.dumps(call.arguments, sort_keys=True, default=str)
    return hashlib.sha256(f"{call.name}\x00{canonical}".encode()).hexdigest()[:16]
