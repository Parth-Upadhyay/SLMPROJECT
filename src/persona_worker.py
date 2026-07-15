from typing import Dict, Any

from .agent_base import AgentBase
from .a2a_bus import A2ABus

class PersonaWorker(AgentBase):
    """Simple persona worker for semantic similarity.
    Returns a dummy distance and drift flag for demonstration.
    """

    def __init__(self, bus: A2ABus):
        self.bus = bus
        # Register self with the bus under a known ID
        self.bus.register("persona_worker", self)

    def handle_request(self, method: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        if method == "embed":
            text = payload.get("text", "")
            # Placeholder: compute a fake distance based on length
            distance = min(1.0, len(text) / 1000.0)
            is_drifted = distance > 0.5
            return {"distance": distance, "is_drifted": is_drifted}
        raise NotImplementedError(f"Unsupported method {method} for PersonaWorker")
