"""
Export PyTorch models to ONNX with dynamic batch size support.

ONNX Model Zoo models typically have fixed batch sizes. This script exports
models with dynamic_axes to enable variable batch inference.
"""

import torch
import torchvision.models as models
import onnx


def export_squeezenet_dynamic(output_path: str = "squeezenet_dynamic.onnx"):
    """Export SqueezeNet1.1 with dynamic batch dimension."""
    model = models.squeezenet1_1(weights=models.SqueezeNet1_1_Weights.IMAGENET1K_V1)
    model.eval()
    
    dummy_input = torch.randn(1, 3, 224, 224)
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    
    print(f"Exported {output_path}")
    print(f"Input: [batch_size, 3, 224, 224]")
    print(f"Output: [batch_size, 1000]")


if __name__ == "__main__":
    export_squeezenet_dynamic()