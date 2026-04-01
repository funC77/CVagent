from typing import Dict, Any
from src.agents.base_agent import BaseAgent
from src.core.communication import Message
import random

class TuningAgent(BaseAgent):
    """
    负责基于算法特性与评估反馈，通过迭代优化获得最佳参数配置。
    """
    def __init__(self):
        super().__init__("TuningAgent")
        # Define search space for parameters
        self.search_space = {
            "gaussian": {"ksize": [(3,3), (5,5), (7,7), (9,9)], "sigmaX": [0, 1.0, 1.5, 2.0]},
            "median": {"ksize": [3, 5, 7, 9]},
            "bilateral": {"d": [5, 9, 15], "sigmaColor": [50, 75, 100], "sigmaSpace": [50, 75, 100]},
            "canny": {"threshold1": [50, 100, 150], "threshold2": [100, 150, 200]},
            "sobel": {"ksize": [3, 5, 7]}
        }

    def receive_message(self, message: Message):
        if message.content.get("action") == "tune_parameters":
            algorithm = message.content.get("algorithm")
            iteration = message.content.get("iteration", 1)
            user_params = message.content.get("user_params")
            self._handle_parameter_tuning(algorithm, iteration, user_params)

    def _handle_parameter_tuning(self, algorithm: str, iteration: int, user_params: Dict[str, Any]):
        if user_params and iteration == 1:
            # First iteration uses user-provided parameters if available
            print(f"[TuningAgent] Iteration {iteration}: Using user-provided parameters: {user_params}")
            self.kb.set("current_params", user_params)
            self.send_message("scheduler", {"status": "success", "params": user_params})
            return
            
        params = {}
        space = self.search_space.get(algorithm, {})
        
        # Simple random search for parameter tuning based on iteration history
        # In a production system, this could use Bayesian Optimization or Grid Search
        # Retrieve history to avoid duplicating exact tests if possible
        history = self.kb.get("tuning_history", [])
        
        for k, v in space.items():
            params[k] = random.choice(v)
            
        print(f"[TuningAgent] Iteration {iteration}: Proposed parameters for {algorithm}: {params}")
        
        # Save to history
        history.append({"iteration": iteration, "params": params})
        self.kb.set("tuning_history", history)
        
        self.kb.set("current_params", params)
        self.send_message("scheduler", {"status": "success", "params": params})
