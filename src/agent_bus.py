import asyncio
import json
import logging
from typing import Dict, List, Callable, Awaitable

logger = logging.getLogger("AgentBus")

class AgentMessage:
    def __init__(self, sender: str, receiver: str, content: str, state_hash: str = "", asi: float = 1.0, schema_valid: bool = True):
        self.sender = sender
        self.receiver = receiver
        self.content = content
        self.state_hash = state_hash
        self.asi = asi
        self.schema_valid = schema_valid

    def to_dict(self) -> Dict:
        return {
            "sender": self.sender,
            "receiver": self.receiver,
            "content": self.content,
            "state_hash": self.state_hash,
            "asi": self.asi,
            "schema_valid": self.schema_valid
        }

class AsynchronousAgentBus:
    def __init__(self):
        self.subscribers: Dict[str, List[Callable[[AgentMessage], Awaitable[None]]]] = {}
        self.message_history: List[AgentMessage] = []
        self.interceptors: List[Callable[[AgentMessage], Awaitable[AgentMessage]]] = []

    def subscribe(self, agent_name: str, callback: Callable[[AgentMessage], Awaitable[None]]):
        if agent_name not in self.subscribers:
            self.subscribers[agent_name] = []
        self.subscribers[agent_name].append(callback)
        logger.info(f"Agent '{agent_name}' subscribed to AgentBus.")

    def add_interceptor(self, interceptor: Callable[[AgentMessage], Awaitable[AgentMessage]]):
        self.interceptors.append(interceptor)

    async def publish(self, message: AgentMessage) -> bool:
        # Run through interceptors (e.g. TelemetryObserver checking drift)
        current_msg = message
        for interceptor in self.interceptors:
            try:
                current_msg = await interceptor(current_msg)
            except Exception as e:
                logger.error(f"Error in A2A interceptor: {e}")
                return False

        self.message_history.append(current_msg)
        
        # Check if the message is quarantined
        if not current_msg.schema_valid or current_msg.asi < 0.35:
            logger.warning(f"A2A Packet from {current_msg.sender} quarantined due to drift/failure.")
            return False

        if current_msg.receiver in self.subscribers:
            tasks = [sub(current_msg) for sub in self.subscribers[current_msg.receiver]]
            await asyncio.gather(*tasks)
            return True
        return False
