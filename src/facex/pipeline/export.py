"""
FaceX — Model Export to ONNX Pipeline

Loads the trained PyTorch checkpoint, exports the model to the ONNX format
with dynamic batch size support, and verifies ONNX Runtime parity.
"""

import argparse
from pathlib import Path
import numpy as np
import yaml
import torch
import onnx
import onnxruntime as ort

from facex.models import EmotionCNN


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def export_to_onnx(
    config_path: str,
    checkpoint_name: str = "best_model.pth",
    output_name: str = "emotion_model.onnx",
):
    """
    Load a PyTorch checkpoint and export the model to ONNX.
    Also performs verification against PyTorch outputs.
    """
    config = load_config(config_path)

    checkpoints_dir = Path(config["paths"]["checkpoints"])
    checkpoint_path = checkpoints_dir / checkpoint_name
    output_path = checkpoints_dir / output_name

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}. "
            "Please run the training pipeline first."
        )

    print("=" * 50)
    print("  FaceX -- Exporting EmotionCNN to ONNX")
    print("=" * 50)
    print(f"Loading checkpoint:  {checkpoint_path}")
    print(f"Target ONNX output:  {output_path}")

    # 1. Initialize and load model
    device = torch.device("cpu")  # Exporting on CPU is safer and standard
    model = EmotionCNN(
        num_classes=config["dataset"]["num_classes"],
        dropout=0.0,  # Disable dropout for export
        batch_norm=config["model"]["batch_norm"],
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 2. Define dummy input and export
    dummy_input = torch.randn(1, 1, 48, 48, dtype=torch.float32)

    # Dynamic axes configuration: batch size (dim 0) is dynamic
    dynamic_axes = {
        "input": {0: "batch_size"},
        "output": {0: "batch_size"},
    }

    print("\nRunning torch.onnx.export...")
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=14,  # Modern opset version
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
    )
    print("Export complete.")

    # 3. Verify ONNX model file
    print("\nVerifying ONNX model graph structure...")
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    print("  --> Model graph is valid.")

    # 4. Parity check: Compare PyTorch vs ONNX Runtime predictions
    print("\nRunning parity check (PyTorch vs ONNX Runtime)...")
    
    # Run PyTorch prediction
    with torch.no_grad():
        py_output = model(dummy_input).numpy()

    # Run ONNX Runtime prediction
    ort_session = ort.InferenceSession(str(output_path))
    ort_inputs = {"input": dummy_input.numpy()}
    ort_outputs = ort_session.run(None, ort_inputs)
    ort_output = ort_outputs[0]

    # Verify predictions are close
    diff = np.abs(py_output - ort_output)
    max_diff = np.max(diff)
    print(f"  Maximum output discrepancy: {max_diff:.2e}")

    if np.allclose(py_output, ort_output, atol=1e-5):
        print("  --> [SUCCESS] PyTorch and ONNX Runtime outputs match!")
    else:
        print("  --> [WARNING] Significant discrepancy in outputs. Check model export.")

    # Run batch size test
    print("\nVerifying dynamic batch size support...")
    batch_input = torch.randn(4, 1, 48, 48, dtype=torch.float32)
    ort_batch_inputs = {"input": batch_input.numpy()}
    ort_batch_outputs = ort_session.run(None, ort_batch_inputs)
    print(f"  Batch input shape:  {batch_input.shape}")
    print(f"  Batch output shape: {ort_batch_outputs[0].shape}")
    
    if ort_batch_outputs[0].shape == (4, config["dataset"]["num_classes"]):
        print("  --> [SUCCESS] Dynamic batching works!")
    else:
        print("  --> [FAIL] Output shape does not match dynamic batch size.")

    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export PyTorch model to ONNX")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Path to config file"
    )
    parser.add_argument(
        "--checkpoint", type=str, default="best_model.pth", help="Checkpoint file name"
    )
    parser.add_argument(
        "--output", type=str, default="emotion_model.onnx", help="Output ONNX file name"
    )
    args = parser.parse_args()

    export_to_onnx(args.config, args.checkpoint, args.output)
