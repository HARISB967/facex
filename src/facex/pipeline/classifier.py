"""
FaceX — Emotion Classifier Module

Wraps the ONNX Runtime session, handles image preprocessing, and performs
forward inference, returning the classified emotion and prediction confidence.
"""

import time
from typing import Dict, Any, Tuple
import cv2
import numpy as np
import onnxruntime as ort

from facex.data import EMOTION_CLASSES


class EmotionClassifier:
    """
    Handles preprocessing and ONNX Runtime inference for facial emotion classification.
    """

    def __init__(self, onnx_path: str, config: Dict[str, Any]):
        self.onnx_path = onnx_path
        self.config = config

        # Parameters from config
        self.target_size = config.get("dataset", {}).get("image_size", 48)
        
        # Normalize stats (calculated from training set)
        self.mean = 0.5077
        self.std = 0.2534

        # Select execution providers
        providers = ["CPUExecutionProvider"]
        available_providers = ort.get_available_providers()
        if "CUDAExecutionProvider" in available_providers:
            providers = ["CUDAExecutionProvider"] + providers
        elif "DmlExecutionProvider" in available_providers:
            providers = ["DmlExecutionProvider"] + providers

        # Initialize ONNX Session
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.active_provider = self.session.get_provider_options().keys()

        # Profiling stats
        self.inference_times = []

        print(f"  --> [OK] Initialized EmotionClassifier:")
        print(f"      Model Path:     {self.onnx_path}")
        print(f"      Resolution:     {self.target_size}x{self.target_size}")
        print(f"      ONNX Provider:  {list(self.active_provider)}")

    def preprocess(self, face_crop: np.ndarray) -> np.ndarray:
        """
        Preprocess raw BGR face crop to match model input shape (1, 1, 48, 48) and scale.
        """
        # 1. Grayscale
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        
        # 2. Resize
        resized = cv2.resize(gray, (self.target_size, self.target_size), interpolation=cv2.INTER_AREA)
        
        # 3. Scale to [0.0, 1.0] and standardize
        normalized = resized.astype(np.float32) / 255.0
        standardized = (normalized - self.mean) / self.std
        
        # 4. Expand dimensions to (1, 1, H, W)
        tensor = np.expand_dims(standardized, axis=(0, 1))
        return tensor

    def predict(self, face_crop: np.ndarray) -> Tuple[str, float]:
        """
        Run inference on a raw BGR face crop.

        Returns:
            Tuple of (predicted_label: str, confidence: float)
        """
        # Preprocess
        model_input = self.preprocess(face_crop)

        # Inference with timing for profiling
        start_time = time.perf_counter()
        ort_outputs = self.session.run(None, {self.input_name: model_input})
        logits = ort_outputs[0]
        end_time = time.perf_counter()

        # Record latency
        latency_ms = (end_time - start_time) * 1000.0
        self.inference_times.append(latency_ms)

        # Keep rolling average of last 100 predictions
        if len(self.inference_times) > 100:
            self.inference_times.pop(0)

        # Postprocessing: Softmax & Class Extraction
        probs = self._softmax(logits)[0]
        pred_class = np.argmax(probs)
        pred_label = EMOTION_CLASSES[pred_class]
        pred_prob = probs[pred_class]

        return pred_label, float(pred_prob)

    def get_average_latency_ms(self) -> float:
        """Get the average inference latency in milliseconds."""
        if not self.inference_times:
            return 0.0
        return sum(self.inference_times) / len(self.inference_times)

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Compute softmax values for each set of scores in x."""
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e_x / e_x.sum(axis=-1, keepdims=True)
