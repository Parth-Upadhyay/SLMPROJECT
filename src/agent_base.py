from src.a2a_bus import A2ABus
import asyncio
from typing import Any, Dict

class AgentBase:
    """Base class for all agents in the synchronous A2A architecture.

    Each agent registers itself with the A2ABus and implements a
    ``handle_request`` method that receives a ``method`` string and a
    ``payload`` dictionary. The method returns a response that will be
    sent back to the caller.

    References:
    - Kim & Lee, 2024 – Async Message Buses for Scalable LLM Orchestration [2]
    """

    def __init__(self, agent_id: str, bus: "A2ABus") -> None:
        self.agent_id = agent_id
        self.bus = bus
        # Register with the bus so others can call us
        self.bus.register(agent_id, self)

    def handle_request(self, method: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch a request to the appropriate handler.

        Sub‑classes should override specific ``_handle_<method>`` methods.
        """
        handler_name = f"_handle_{method}"
        if hasattr(self, handler_name):
            handler = getattr(self, handler_name)
            return handler(payload)
        raise NotImplementedError(f"Method {method} not implemented in {self.__class__.__name__}")

    # Helper to make synchronous calls to other agents via the bus
    def call_agent(self, target_id: str, method: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self.bus.call_sync(target_id, method, payload)

    # Optional async helper used by agents that need to run async code internally
    def run_async(self, coro):
        return asyncio.run(coro)
