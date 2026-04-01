import json
from typing import Any, Dict

class KnowledgeBase:
    """
    共享知识库，用于存储算法特征、历史最佳参数、当前评估结果等信息。
    """
    def __init__(self):
        self._data: Dict[str, Any] = {
            "image_features": {},
            "algorithms": {
                "denoising": ["gaussian", "median", "bilateral"],
                "edge_detection": ["canny", "sobel"]
            },
            "history_best_params": {},
            "current_metrics": {},
            "weights": {
                "processing_time": 0.3,
                "accuracy": 0.5,
                "output_quantity": 0.2
            }
        }

    def set(self, key: str, value: Any):
        self._data[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def update(self, key: str, updates: Dict[str, Any]):
        if key not in self._data:
            self._data[key] = {}
        if isinstance(self._data[key], dict):
            self._data[key].update(updates)

    def export(self) -> str:
        return json.dumps(self._data, indent=4)

    def update_weights(self, time_weight: float, acc_weight: float, quant_weight: float):
        total = time_weight + acc_weight + quant_weight
        if total > 0:
            self._data["weights"] = {
                "processing_time": time_weight / total,
                "accuracy": acc_weight / total,
                "output_quantity": quant_weight / total
            }
