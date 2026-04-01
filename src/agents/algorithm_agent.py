import cv2
import numpy as np
from typing import Dict, Any
from src.agents.base_agent import BaseAgent
from src.core.communication import Message

class AlgorithmAgent(BaseAgent):
    """
    负责根据输入图像特征与任务需求，自动选择最优算法或组合。
    """
    def __init__(self):
        super().__init__("AlgorithmAgent")

    def receive_message(self, message: Message):
        if message.content.get("action") == "select_algorithm":
            task_type = message.content.get("task_type")
            image_path = message.content.get("image_path")
            self._handle_algorithm_selection(task_type, image_path)

    def _estimate_noise(self, image: np.ndarray) -> float:
        # A simple method to estimate noise variance
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        # Using Laplacian variance as a proxy for detail vs noise
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return float(np.var(laplacian))

    def _handle_algorithm_selection(self, task_type: str, image_path: str):
        print(f"[AlgorithmAgent] Analyzing image {image_path} for task {task_type}")
        image = cv2.imread(image_path)
        if image is None:
            print(f"[AlgorithmAgent] Error reading image: {image_path}")
            self.send_message("scheduler", {"status": "error", "message": "Image not found"})
            return

        noise_variance = self._estimate_noise(image)
        contrast = float(image.std())

        # Update KB with image features
        self.kb.update("image_features", {
            "noise_variance": noise_variance,
            "contrast": contrast,
            "shape": image.shape
        })
        
        selected_algorithm = None
        
        if task_type == "denoising":
            if noise_variance > 1000:
                selected_algorithm = "median" # Better for salt-and-pepper / high impulse noise
            elif contrast < 30:
                selected_algorithm = "bilateral" # Preserves edges better in low contrast
            else:
                selected_algorithm = "gaussian" # General white noise
        elif task_type == "edge_detection":
            if noise_variance > 500:
                selected_algorithm = "canny" # More robust to noise
            else:
                selected_algorithm = "sobel"
        else:
            selected_algorithm = "unknown"
            
        print(f"[AlgorithmAgent] Selected Algorithm: {selected_algorithm} (Noise Var: {noise_variance:.2f}, Contrast: {contrast:.2f})")
        
        self.kb.set("selected_algorithm", selected_algorithm)
        self.send_message("scheduler", {
            "status": "success", 
            "algorithm": selected_algorithm
        })
