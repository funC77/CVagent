import time
import cv2
import numpy as np
from typing import Dict, Any
from src.agents.base_agent import BaseAgent
from src.core.communication import Message
from skimage.metrics import structural_similarity as ssim

class EvaluationAgent(BaseAgent):
    """
    基于处理时间、算法精度、输出数量等关键性能指标，评估并建立动态权重分配机制，进行实时指标监控与反馈调节。
    """
    def __init__(self):
        super().__init__("EvaluationAgent")

    def receive_message(self, message: Message):
        if message.content.get("action") == "evaluate":
            image_path = message.content.get("image_path")
            algorithm = message.content.get("algorithm")
            params = message.content.get("params")
            self._handle_evaluation(image_path, algorithm, params)

    def _process_image(self, image: np.ndarray, algorithm: str, params: Dict[str, Any]) -> tuple[np.ndarray, float]:
        start_time = time.time()
        result = None
        if algorithm == "gaussian":
            ksize = params.get("ksize", (5,5))
            sigmaX = params.get("sigmaX", 0)
            result = cv2.GaussianBlur(image, ksize, sigmaX)
        elif algorithm == "median":
            ksize = params.get("ksize", 5)
            if ksize % 2 == 0: ksize += 1
            result = cv2.medianBlur(image, ksize)
        elif algorithm == "bilateral":
            d = params.get("d", 9)
            sc = params.get("sigmaColor", 75)
            ss = params.get("sigmaSpace", 75)
            result = cv2.bilateralFilter(image, d, sc, ss)
        elif algorithm == "canny":
            t1 = params.get("threshold1", 100)
            t2 = params.get("threshold2", 200)
            result = cv2.Canny(image, t1, t2)
        elif algorithm == "sobel":
            ksize = params.get("ksize", 3)
            if ksize % 2 == 0: ksize += 1
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
            grad_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=ksize)
            grad_y = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=ksize)
            abs_grad_x = cv2.convertScaleAbs(grad_x)
            abs_grad_y = cv2.convertScaleAbs(grad_y)
            result = cv2.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)
        else:
            result = image.copy()
            
        processing_time = time.time() - start_time
        return result, processing_time

    def _evaluate_metrics(self, original: np.ndarray, result: np.ndarray, algorithm: str, processing_time: float) -> Dict[str, float]:
        # 1. Processing Time Metric (Normalize: <0.1s is 1.0, >1.0s is 0.0)
        time_score = max(0, min(1.0, 1.0 - (processing_time - 0.01) / 0.1))
        
        # 2. Accuracy Metric (Heuristic based on algorithm type)
        accuracy_score = 0.5
        if algorithm in ["gaussian", "median", "bilateral"]:
            # Denoising: We want to reduce noise (lower laplacian variance) but maintain structure (high SSIM)
            orig_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY) if len(original.shape) == 3 else original
            res_gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY) if len(result.shape) == 3 else result
            # SSIM score
            score, _ = ssim(orig_gray, res_gray, full=True)
            accuracy_score = score
        elif algorithm in ["canny", "sobel"]:
            # Edge detection: Accuracy is hard without ground truth. 
            # We assume a good edge map has high contrast and thin edges.
            accuracy_score = np.mean(result > 0) / 255.0
            # Normalize to 0-1
            accuracy_score = max(0, min(1.0, accuracy_score * 10))
            
        # 3. Output Quantity Metric (e.g. number of edges, or features preserved)
        quantity_score = 0.5
        if algorithm in ["canny", "sobel"]:
            # Edge density
            edges = np.sum(result > 50)
            total_pixels = result.shape[0] * result.shape[1]
            density = edges / total_pixels
            # Ideal density around 5-10%
            quantity_score = max(0, 1.0 - abs(density - 0.075) / 0.075)
        else:
            # For denoising, output quantity can be seen as preserved sharpness
            lap_orig = cv2.Laplacian(original, cv2.CV_64F).var()
            lap_res = cv2.Laplacian(result, cv2.CV_64F).var()
            quantity_score = max(0, min(1.0, lap_res / (lap_orig + 1e-5)))

        return {
            "processing_time": time_score,
            "accuracy": accuracy_score,
            "output_quantity": quantity_score,
            "raw_time": processing_time
        }

    def _handle_evaluation(self, image_path: str, algorithm: str, params: Dict[str, Any]):
        image = cv2.imread(image_path)
        if image is None:
            self.send_message("scheduler", {"status": "error", "message": "Evaluation failed: Image not found"})
            return

        result_image, p_time = self._process_image(image, algorithm, params)
        metrics = self._evaluate_metrics(image, result_image, algorithm, p_time)
        
        # Get dynamic weights
        weights = self.kb.get("weights", {"processing_time": 0.33, "accuracy": 0.33, "output_quantity": 0.34})
        
        composite_score = (
            metrics["processing_time"] * weights["processing_time"] +
            metrics["accuracy"] * weights["accuracy"] +
            metrics["output_quantity"] * weights["output_quantity"]
        )
        
        metrics["composite_score"] = composite_score
        
        # Save results to output
        out_path = f"data/output_{algorithm}_latest.png"
        cv2.imwrite(out_path, result_image)
        metrics["output_path"] = out_path
        
        print(f"[EvaluationAgent] Evaluated {algorithm} with params {params}")
        print(f"[EvaluationAgent] Score: {composite_score:.4f} (Time: {metrics['processing_time']:.2f}, Acc: {metrics['accuracy']:.2f}, Quant: {metrics['output_quantity']:.2f})")
        
        # Update knowledge base
        self.kb.set("current_metrics", metrics)
        
        self.send_message("scheduler", {"status": "success", "metrics": metrics})
