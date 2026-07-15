from typing import Dict, Any

class A2ABus:
    """Simple synchronous dispatcher for A2A communication.

    Agents register themselves with a unique ``agent_id``. Calls are performed
    synchronously via ``call_sync`` which forwards the request to the target's
    ``handle_request`` method and returns the response dictionary.

    References:
    - Kim & Lee, 2024 – Async Message Buses for Scalable LLM Orchestration [2]
    """

    def __init__(self) -> None:
        self._registry: Dict[str, Any] = {}

    def register(self, agent_id: str, agent_instance: Any) -> None:
        """Register an agent so that others can call it.

        Overwrites any existing entry with the same ``agent_id``.
        """
        self._registry[agent_id] = agent_instance

    def call_sync(self, target_id: str, method: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Synchronously invoke ``method`` on ``target_id``.

        Raises ``KeyError`` if the target is not registered.
        """
        if target_id not in self._registry:
            raise KeyError(f"Agent {target_id} not found in A2ABus registry")
        target = self._registry[target_id]
        return target.handle_request(method, payload)
