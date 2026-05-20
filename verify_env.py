"""
FaceX Environment Verification Script
Run this after installing dependencies to confirm everything works.
"""

import sys
import importlib


def check_dependency(name: str, import_name: str = None) -> bool:
    """Try importing a package and report its version."""
    import_name = import_name or name
    try:
        mod = importlib.import_module(import_name)
        version = getattr(mod, "__version__", "unknown")
        print(f"  [OK]   {name:20s} v{version}")
        return True
    except ImportError:
        print(f"  [FAIL] {name:20s} NOT INSTALLED")
        return False


def main():
    print("=" * 50)
    print("  FaceX -- Environment Verification")
    print("=" * 50)
    print(f"\nPython: {sys.version}\n")

    deps = [
        ("PyTorch",       "torch"),
        ("TorchVision",   "torchvision"),
        ("OpenCV",        "cv2"),
        ("MediaPipe",     "mediapipe"),
        ("ONNX",          "onnx"),
        ("ONNX Runtime",  "onnxruntime"),
        ("NumPy",         "numpy"),
        ("Pandas",        "pandas"),
        ("Matplotlib",    "matplotlib"),
        ("Seaborn",       "seaborn"),
        ("Pillow",        "PIL"),
        ("scikit-learn",  "sklearn"),
        ("scikit-image",  "skimage"),
        ("tqdm",          "tqdm"),
        ("TensorBoard",   "tensorboard"),
    ]

    print("Core Dependencies:")
    print("-" * 50)
    results = [check_dependency(name, imp) for name, imp in deps]

    # Check CUDA availability
    print("\nHardware Acceleration:")
    print("-" * 50)
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            print(f"  [OK]   CUDA available -- {torch.cuda.get_device_name(0)}")
            print(f"         CUDA version: {torch.version.cuda}")
        else:
            print("  [WARN] CUDA not available -- training will use CPU")
            print("         (This is fine for development/small datasets)")
    except Exception:
        print("  [WARN] Could not check CUDA status")

    # Summary
    passed = sum(results)
    total = len(results)
    print(f"\n{'=' * 50}")
    print(f"  Result: {passed}/{total} dependencies installed")

    if passed == total:
        print("  Environment is ready! You can start Phase 1.")
    else:
        print("  Some dependencies are missing. Run:")
        print("     pip install -r requirements.txt")
    print(f"{'=' * 50}")

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
