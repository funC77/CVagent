import time
from typing import Dict, Any, List
from src.core.communication import CommunicationBus, Message
from src.core.knowledge_base import KnowledgeBase
from src.agents.base_agent import BaseAgent

class WorkflowScheduler:
    """
    负责Agent间的串行化协作流程调度，支持循环迭代优化
    """
    def __init__(self, bus: CommunicationBus, kb: KnowledgeBase):
        self.bus = bus
        self.kb = kb
        self.agents: Dict[str, BaseAgent] = {}
        self.max_iterations = 3
        self.current_iteration = 0

    def register_agent(self, agent: BaseAgent):
        self.agents[agent.name] = agent
        self.bus.subscribe(agent.name, agent.receive_message)
        agent.set_bus(self.bus)
        agent.set_kb(self.kb)

    def execute_workflow(self, task_type: str, image_path: str, user_params: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        启动工作流，执行：
        1. Resource Check
        2. Algorithm Selection
        3. Parameter Tuning (Iterative)
        4. Performance Evaluation (Iterative)
        """
        self.current_iteration = 0
        best_result = None
        best_score = -float('inf')

        print(f"[{time.strftime('%H:%M:%S')}] Workflow Started: {task_type} on {image_path}")
        
        # 1. Resource Check
        resource_msg = Message(
            sender="scheduler",
            receiver="ResourceAgent",
            content={"action": "check_resources", "task_type": task_type}
        )
        self.bus.publish(resource_msg)
        time.sleep(0.1) # Simulate async processing
        
        # 2. Algorithm Selection
        algo_msg = Message(
            sender="scheduler",
            receiver="AlgorithmAgent",
            content={"action": "select_algorithm", "task_type": task_type, "image_path": image_path}
        )
        self.bus.publish(algo_msg)
        time.sleep(0.1)

        selected_algorithm = self.kb.get("selected_algorithm")
        if not selected_algorithm:
            return {"status": "error", "message": "Failed to select an algorithm"}

        # Iteration Loop for Tuning & Evaluation
        for i in range(self.max_iterations):
            self.current_iteration = i + 1
            print(f"[{time.strftime('%H:%M:%S')}] Iteration {self.current_iteration} started.")

            # 3. Parameter Tuning
            tune_msg = Message(
                sender="scheduler",
                receiver="TuningAgent",
                content={
                    "action": "tune_parameters",
                    "algorithm": selected_algorithm,
                    "iteration": self.current_iteration,
                    "user_params": user_params
                }
            )
            self.bus.publish(tune_msg)
            time.sleep(0.1)
            
            # 4. Performance Evaluation
            eval_msg = Message(
                sender="scheduler",
                receiver="EvaluationAgent",
                content={
                    "action": "evaluate",
                    "image_path": image_path,
                    "algorithm": selected_algorithm,
                    "params": self.kb.get("current_params")
                }
            )
            self.bus.publish(eval_msg)
            time.sleep(0.1)

            # Check evaluation result
            current_eval = self.kb.get("current_metrics")
            score = current_eval.get("composite_score", 0)
            
            if score > best_score:
                best_score = score
                best_result = {
                    "algorithm": selected_algorithm,
                    "params": self.kb.get("current_params"),
                    "metrics": current_eval,
                    "iteration": self.current_iteration
                }
                
            # If the score is highly satisfactory, break early
            if score > 0.95:
                print(f"[{time.strftime('%H:%M:%S')}] Early stopping criteria met with score: {score:.4f}")
                break

        print(f"[{time.strftime('%H:%M:%S')}] Workflow Completed. Best Score: {best_score:.4f}")
        return best_result
