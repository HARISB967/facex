"""
FaceX — ONNX Inference Benchmarking

Profiles the exported ONNX model's execution performance (latency, throughput)
and computes distribution percentiles (P50, P95, P99) to validate edge fitness.
"""

import argparse
import time
from pathlib import Path
import numpy as np
import yaml
import onnxruntime as ort


def run_benchmark(config_path: str, num_runs: int = 500, warmup_runs: int = 50):
    """
    Profile raw ONNX Runtime inference latency on a dummy face image.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    onnx_path = Path(config["paths"]["checkpoints"]) / "emotion_model.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found at {onnx_path}")

    # Set up session
    providers = ["CPUExecutionProvider"]
    available_providers = ort.get_available_providers()
    if "CUDAExecutionProvider" in available_providers:
        providers = ["CUDAExecutionProvider"] + providers
    elif "DmlExecutionProvider" in available_providers:
        providers = ["DmlExecutionProvider"] + providers

    session = ort.InferenceSession(str(onnx_path), providers=providers)
    input_name = session.get_inputs()[0].name
    
    # 48x48 single channel grayscale image representation
    dummy_input = np.random.randn(1, 1, 48, 48).astype(np.float32)

    print("=" * 60)
    print("  FaceX -- ONNX Runtime Latency Profiler")
    print("=" * 60)
    print(f"Model File:      {onnx_path}")
    print(f"Hardware Dev:    {session.get_providers()}")
    print(f"Active Provider: {list(session.get_provider_options().keys())}")
    print(f"Warmup Runs:     {warmup_runs}")
    print(f"Benchmark Runs:  {num_runs}")

    # 1. Warm-up
    for _ in range(warmup_runs):
        session.run(None, {input_name: dummy_input})

    # 2. Main benchmarking
    latencies = []
    for _ in range(num_runs):
        start = time.perf_counter()
        session.run(None, {input_name: dummy_input})
        end = time.perf_counter()
        # convert to milliseconds
        latencies.append((end - start) * 1000.0)

    # 3. Compute stats
    latencies = np.array(latencies)
    mean_lat = np.mean(latencies)
    median_lat = np.median(latencies)
    std_lat = np.std(latencies)
    p90_lat = np.percentile(latencies, 90)
    p95_lat = np.percentile(latencies, 95)
    p99_lat = np.percentile(latencies, 99)
    fps = 1000.0 / mean_lat

    print("-" * 60)
    print("  Performance Statistics")
    print("-" * 60)
    print(f"  Mean Latency:       {mean_lat:.3f} ms")
    print(f"  Median Latency:     {median_lat:.3f} ms")
    print(f"  Std Deviation:      {std_lat:.3f} ms")
    print(f"  90th Percentile:    {p90_lat:.3f} ms")
    print(f"  95th Percentile:    {p95_lat:.3f} ms")
    print(f"  99th Percentile:    {p99_lat:.3f} ms")
    print(f"  Throughput (FPS):   {fps:.1f} frames/sec")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Profile ONNX model inference")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Path to config file"
    )
    parser.add_argument(
        "--runs", type=int, default=500, help="Number of benchmark iterations"
    )
    parser.add_argument(
        "--warmup", type=int, default=50, help="Number of warm-up iterations"
    )
    args = parser.parse_args()

    run_benchmark(args.config, args.runs, args.warmup)
