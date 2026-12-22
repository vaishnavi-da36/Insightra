from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentResult:
    agent_name: str
    status: str  # 'completed', 'failed', 'skipped'
    output: dict[str, Any] = field(default_factory=dict)
    logs: list[str] = field(default_factory=list)
    error: str | None = None


class BaseAgent:
    name: str = "Base Agent"
    step_order: int = 0

    def run(self, context: dict[str, Any]) -> AgentResult:
        raise NotImplementedError
