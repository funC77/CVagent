import psutil
from typing import Dict, Any
from src.agents.base_agent import BaseAgent
from src.core.communication import Message

class ResourceAgent(BaseAgent):
    """
    负责监控系统资源，动态分配计算资源，确保系统稳定性。
    """
    def __init__(self):
        super().__init__("ResourceAgent")

    def receive_message(self, message: Message):
        if message.content.get("action") == "check_resources":
            task_type = message.content.get("task_type")
            self._handle_resource_check(task_type)

    def _handle_resource_check(self, task_type: str):
        cpu_usage = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()
        
        # 简单策略：根据当前资源决定是否限制处理尺寸或降采样
        scale_factor = 1.0
        if memory.percent > 85 or cpu_usage > 90:
            scale_factor = 0.5
            print(f"[ResourceAgent] Warning: High resource usage (CPU: {cpu_usage}%, Mem: {memory.percent}%). Downscaling image processing.")
        else:
            print(f"[ResourceAgent] Resource check passed (CPU: {cpu_usage}%, Mem: {memory.percent}%). Proceeding normally.")

        # Update knowledge base
        self.kb.update("resource_status", {
            "cpu_percent": cpu_usage,
            "memory_percent": memory.percent,
            "scale_factor": scale_factor,
            "can_process": memory.percent < 95
        })

        self.send_message("scheduler", {"status": "success", "scale_factor": scale_factor})
