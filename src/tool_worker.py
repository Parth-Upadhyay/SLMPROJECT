from typing import Dict, Any

from .agent_base import AgentBase
from .a2a_bus import A2ABus

class ToolWorker(AgentBase):
    """Tool worker placeholder that pretends to process context.
    Returns dummy token count and drift flag.
    """

    def __init__(self, bus: A2ABus):
        self.bus = bus
        self.bus.register("tool_worker", self)

    def handle_request(self, method: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        if method == "context":
            messages = payload.get("messages", [])
            # Simple heuristic: count total characters as tokens
            token_estimate = sum(len(str(m.get("content", ""))) for m in messages)
            ratio = token_estimate / 1000.0  # dummy ratio
            return {"tokens": token_estimate, "ratio": ratio, "is_drifted": ratio > 0.5}
        raise NotImplementedError(f"Unsupported method {method} for ToolWorker")
