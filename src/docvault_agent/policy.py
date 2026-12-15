"""Approval policy: which tool calls run on their own and which wait for a human.

The decision is made from the tool's declared risk and the run's state, never from the
model's own judgement or the tool's arguments alone:

| risk        | default            | auto-approved tool      | run tainted by injection |
|-------------|--------------------|-------------------------|--------------------------|
| read        | run                | run                     | run                      |
| write       | ask                | run                     | ask                      |
| destructive | ask                | ask (cannot be waived)  | ask                      |
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from docvault_agent.state import Risk, RunState
from docvault_agent.tools.base import AgentTool


class Decision(StrEnum):
    RUN = "run"
    ASK = "ask"


@dataclass(slots=True)
class Verdict:
    decision: Decision
    reason: str


class ApprovalPolicy:
    def __init__(self, auto_approve: set[str] | None = None) -> None:
        self.auto_approve = auto_approve or set()

    def decide(self, tool: AgentTool, state: RunState) -> Verdict:
        if tool.risk is Risk.READ:
            return Verdict(Decision.RUN, "read-only")
        if tool.risk is Risk.DESTRUCTIVE:
            return Verdict(Decision.ASK, "destructive actions always need approval")
        if state.tainted:
            return Verdict(
                Decision.ASK,
                "this run has read content flagged as possible prompt injection, so every "
                "write needs approval",
            )
        if tool.auto_approve or tool.name in self.auto_approve:
            return Verdict(Decision.RUN, "write auto-approved by configuration")
        return Verdict(Decision.ASK, "writes need approval")
