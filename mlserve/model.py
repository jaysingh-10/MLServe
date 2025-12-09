"""
ONNX model loader with automatic batching and GPU support.

Detects whether models support dynamic batching at runtime and selects
the appropriate inference strategy automatically. Supports CPU and CUDA GPU inference.
"""

import onnxruntime as ort
import numpy as np
from typing import List
import logging
import urllib.request
import os

logger = logging.getLogger(__name__)


class ONNXModel:
    """
    ONNX Runtime wrapper with automatic batch mode detection and GPU support.
    
    Supports both dynamic batch (multiple inputs per inference call) and
    fixed batch (sequential processing) models. Automatically uses GPU if available.
    """
    
    def __init__(self, model_path: str, providers: List[str] = None, use_gpu: bool = True):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Auto-detect best available execution provider
        if providers is None:
            providers = self._get_available_providers(use_gpu)
        
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 4
        sess_options.inter_op_num_threads = 2
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        logger.info(f"Loading ONNX model: {model_path}")
        logger.info(f"Requested providers: {providers}")
        
        self.session = ort.InferenceSession(
            model_path, 
            sess_options=sess_options,
            providers=providers
        )
        
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_name = self.session.get_outputs()[0].name
        self.output_shape = self.session.get_outputs()[0].shape
        
        self.supports_dynamic_batch = self._check_dynamic_batch_support()
        
        actual_provider = self.session.get_providers()[0]
        batch_mode = "dynamic" if self.supports_dynamic_batch else "fixed"
        
        logger.info(
            f"Model loaded - Input: {self.input_name}{self.input_shape}, "
            f"Output: {self.output_name}{self.output_shape}"
        )
        logger.info(f"Execution provider: {actual_provider}, Batch mode: {batch_mode}")
    
    def _get_available_providers(self, use_gpu: bool) -> List[str]:
        """Detect and return available execution providers."""
        available = ort.get_available_providers()
        
        if not use_gpu:
            return ['CPUExecutionProvider']
        
        # Priority: CUDA > ROCm > CPU
        if 'CUDAExecutionProvider' in available:
            logger.info("CUDA GPU detected")
            return ['CUDAExecutionProvider', 'CPUExecutionProvider']
        elif 'ROCMExecutionProvider' in available:
            logger.info("ROCm GPU detected")
            return ['ROCMExecutionProvider', 'CPUExecutionProvider']
        else:
            logger.info("No GPU detected, using CPU")
            return ['CPUExecutionProvider']
    
    def _check_dynamic_batch_support(self) -> bool:
        """Test if model accepts variable batch sizes."""
        try:
            test_input = np.random.randn(2, 3, 224, 224).astype(np.float32)
            self.session.run([self.output_name], {self.input_name: test_input})
            return True
        except Exception as e:
            if "invalid dimensions" in str(e).lower() or "expected: 1" in str(e).lower():
                return False
            logger.warning(f"Could not detect batch support: {e}")
            return True
    
    def predict_batch(self, inputs: List[np.ndarray]) -> List[np.ndarray]:
        """Run inference on a batch of inputs."""
        if not inputs:
            return []
        
        if self.supports_dynamic_batch:
            return self._predict_batch_dynamic(inputs)
        else:
            return self._predict_batch_sequential(inputs)
    
    def _predict_batch_dynamic(self, inputs: List[np.ndarray]) -> List[np.ndarray]:
        """Process multiple inputs in single inference call."""
        batch = np.stack(inputs, axis=0).astype(np.float32)
        outputs = self.session.run([self.output_name], {self.input_name: batch})
        return [outputs[0][i] for i in range(len(inputs))]
    
    def _predict_batch_sequential(self, inputs: List[np.ndarray]) -> List[np.ndarray]:
        """Process inputs sequentially for fixed batch size models."""
        predictions = []
        for inp in inputs:
            inp_batched = np.expand_dims(inp, axis=0).astype(np.float32)
            output = self.session.run([self.output_name], {self.input_name: inp_batched})
            predictions.append(output[0][0])
        return predictions
    
    def predict_single(self, input_data: np.ndarray) -> np.ndarray:
        """Convenience method for single input."""
        predictions = self.predict_batch([input_data])
        return predictions[0]
    
    def get_model_info(self) -> dict:
        return {
            "input_name": self.input_name,
            "input_shape": self.input_shape,
            "output_name": self.output_name,
            "output_shape": self.output_shape,
            "providers": self.session.get_providers(),
            "supports_dynamic_batch": self.supports_dynamic_batch
        }


def download_resnet50(output_path: str = "resnet50.onnx") -> str:
    """Download ResNet50 from ONNX Model Zoo (fixed batch size)."""
    if os.path.exists(output_path):
        logger.info(f"Model already exists: {output_path}")
        return output_path
    
    url = "https://github.com/onnx/models/raw/main/Computer_Vision/resnet50_Opset16_timm/resnet50_Opset16.onnx"
    
    logger.info(f"Downloading ResNet50 (~98MB)...")
    
    opener = urllib.request.build_opener()
    opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
    urllib.request.install_opener(opener)
    
    urllib.request.urlretrieve(url, output_path)
    logger.info(f"Downloaded to {output_path}")
    return output_path


def create_dummy_input(batch_size: int = 1) -> np.ndarray:
    """Create random test input."""
    return np.random.randn(batch_size, 3, 224, 224).astype(np.float32)