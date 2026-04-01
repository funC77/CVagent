import time
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
import uuid

@dataclass
class Message:
    sender: str
    receiver: str
    content: Dict[str, Any]
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)
    reply_to: Optional[str] = None

class CommunicationBus:
    def __init__(self):
        self.history = []
        self.subscribers = {}

    def subscribe(self, agent_name: str, callback):
        self.subscribers[agent_name] = callback

    def publish(self, message: Message):
        self.history.append(message)
        if message.receiver in self.subscribers:
            self.subscribers[message.receiver](message)
        elif message.receiver == "broadcast":
            for agent_name, callback in self.subscribers.items():
                if agent_name != message.sender:
                    callback(message)

    def get_history(self):
        return self.history

    def get_logs(self):
        return [f"[{m.timestamp:.2f}] {m.sender} -> {m.receiver}: {m.content.get('action', m.content.get('status', ''))}" for m in self.history]
