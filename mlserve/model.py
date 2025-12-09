"""
ONNX model loader and batched inference.

ONNX Runtime provides cross-platform model inference with good CPU performance.
Batching is critical - processing 32 inputs together is ~3-4x faster than
32 individual inferences due to better vectorization and cache utilization.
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
    ONNX Runtime wrapper with batched inference support.
    
    Configured for optimal CPU performance with:
    - Multiple threads for intra-op parallelism (within layers)
    - Graph optimizations enabled
    - Session reuse across requests
    """
    
    def __init__(self, model_path: str, providers: List[str] = None):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        if providers is None:
            providers = ['CPUExecutionProvider']
        
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 4
        sess_options.inter_op_num_threads = 2
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        logger.info(f"Loading ONNX model: {model_path}")
        self.session = ort.InferenceSession(
            model_path, 
            sess_options=sess_options,
            providers=providers
        )
        
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_name = self.session.get_outputs()[0].name
        self.output_shape = self.session.get_outputs()[0].shape
        
        logger.info(
            f"Model loaded - Input: {self.input_name}{self.input_shape}, "
            f"Output: {self.output_name}{self.output_shape}"
        )
    
    def predict_batch(self, inputs: List[np.ndarray]) -> List[np.ndarray]:
        """
        Run batched inference.
        
        Note: Some ONNX models have fixed batch_size=1. In that case, we iterate
        over inputs. True batching models will process all inputs at once.
        """
        if not inputs:
            return []
        
        batch_size = len(inputs)
        
        try:
            # Try batched inference first (most efficient)
            batch = np.stack(inputs, axis=0).astype(np.float32)
            
            logger.debug(f"Running batched inference: batch_size={batch_size}")
            
            outputs = self.session.run(
                [self.output_name], 
                {self.input_name: batch}
            )
            
            predictions = [outputs[0][i] for i in range(batch_size)]
            return predictions
            
        except Exception as e:
            # If batching fails (fixed batch_size=1), iterate over inputs
            if "invalid dimensions" in str(e).lower() or "expected: 1" in str(e).lower():
                logger.debug(f"Model has fixed batch_size=1, iterating over {batch_size} inputs")
                
                predictions = []
                for inp in inputs:
                    # Add batch dimension
                    inp_batched = np.expand_dims(inp, axis=0).astype(np.float32)
                    output = self.session.run(
                        [self.output_name], 
                        {self.input_name: inp_batched}
                    )
                    predictions.append(output[0][0])
                
                return predictions
            else:
                logger.error(f"Inference failed: {e}")
                raise
    
    def predict_single(self, input_data: np.ndarray) -> np.ndarray:
        predictions = self.predict_batch([input_data])
        return predictions[0]
    
    def get_model_info(self) -> dict:
        return {
            "input_name": self.input_name,
            "input_shape": self.input_shape,
            "output_name": self.output_name,
            "output_shape": self.output_shape,
            "providers": self.session.get_providers()
        }


def download_resnet50(output_path: str = "resnet50.onnx") -> str:
    """
    Download pre-trained ResNet50 from ONNX Model Zoo.
    
    Model details:
    - Input: [batch, 3, 224, 224] RGB images (ImageNet normalized)
    - Output: [batch, 1000] class probabilities
    - Size: ~98 MB
    """
    if os.path.exists(output_path):
        logger.info(f"Model already exists: {output_path}")
        return output_path
    
    url = "https://github.com/onnx/models/raw/main/Computer_Vision/resnet50_Opset16_timm/resnet50_Opset16.onnx"
    
    logger.info(f"Downloading ResNet50 (~98MB)...")
    logger.info("This may take a few minutes...")
    
    try:
        opener = urllib.request.build_opener()
        opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
        urllib.request.install_opener(opener)
        
        urllib.request.urlretrieve(url, output_path)
        logger.info(f"Downloaded to {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"Download failed: {e}")
        logger.info("Manual download: https://github.com/onnx/models/raw/main/Computer_Vision/resnet50_Opset16_timm/resnet50_Opset16.onnx")
        raise


def create_dummy_input(batch_size: int = 1) -> np.ndarray:
    """Create random test input matching ResNet50 expected shape."""
    return np.random.randn(batch_size, 3, 224, 224).astype(np.float32)