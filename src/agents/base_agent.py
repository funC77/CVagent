from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from src.core.communication import CommunicationBus, Message
from src.core.knowledge_base import KnowledgeBase

class BaseAgent(ABC):
    def __init__(self, name: str):
        self.name = name
        self.bus: Optional[CommunicationBus] = None
        self.kb: Optional[KnowledgeBase] = None
        
    def set_bus(self, bus: CommunicationBus):
        self.bus = bus
        
    def set_kb(self, kb: KnowledgeBase):
        self.kb = kb

    def send_message(self, receiver: str, content: Dict[str, Any], reply_to: Optional[str] = None):
        if self.bus:
            msg = Message(
                sender=self.name,
                receiver=receiver,
                content=content,
                reply_to=reply_to
            )
            self.bus.publish(msg)

    @abstractmethod
    def receive_message(self, message: Message):
        """
        处理接收到的消息
        """
        pass
