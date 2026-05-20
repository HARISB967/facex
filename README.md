# FaceX — Edge-Native Empathic Desktop Agent

FaceX is an edge-native, emotionally intelligent desktop companion that runs entirely on your local machine. By combining a lightweight VGG-style computer vision model, temporal state smoothing, and modular agentic orchestration, FaceX reads real-time webcam inputs to detect, classify, and intelligently react to your current emotional state (e.g., triggering focus aids, system notifications, or calming ambient channels).

## 🚀 Key Engineering Highlights

- **Privacy & Edge-Native Design:** Zero webcam feeds ever leave the host machine. Face detection and classification are computed locally via Google MediaPipe and an edge-optimized ONNX model, running at **1.5ms inference latency** (640+ FPS) on CPU.
- **Robust Training Pipeline:** The classifier is a VGG-style PyTorch CNN (`EmotionCNN`) custom-trained on the FER-2013 dataset. It handles class imbalance via computed stratification weights and features Cosine Annealing, validation early stopping, and automatic PyTorch Amp mixed precision.
- **Temporal State Smoothing:** Implements a rolling-queue smoothing window (default: 5 seconds). To trigger a transition and fire ambient actions, an emotional state must represent at least **70% of the prediction queue history**, preventing accidental triggers from transient facial expressions or momentary classification jitter.
- **Asynchronous Command Execution:** Active state transitions execute custom shell commands mapped in `configs/default.yaml` (e.g., launching calming links, toggling DND settings, or sending native Windows Toast Notifications) via non-blocking asynchronous sub-processes.

---

## 🗺️ System Architecture

```mermaid
graph TD
    A[Webcam Feed cv2.VideoCapture] -->|BGR Frame| B[FaceDetector Haar Cascade]
    B -->|Face Bounding Box| C[Crop & Preprocessing Grayscale, Resize, Standardize]
    C -->|48x48 Grayscale Tensor| D[EmotionClassifier ONNX Runtime]
    D -->|Raw Logits & Softmax| E[Prediction Stream]
    E -->|Emotion & Confidence| F[AgentOrchestrator State Queue]
    F -->|Dilution check >= 70% & Cooldown check| G{Transition State?}
    G -->|Yes| H[Asynchronous Action Subprocess]
    G -->|No| I[Maintain Active State]
    H -->|Action Trigger| J[Windows Toast / Calming Links / Shell commands]
```

---

## 📊 Performance & Profiling

Profiling was performed on an AMD Ryzen/Intel Host running the exported ONNX model (`CPUExecutionProvider`):

| Metric | CPU Performance |
| :--- | :--- |
| **P50 (Median) Latency** | 1.516 ms |
| **Mean Latency** | 1.557 ms |
| **P95 Latency** | 1.755 ms |
| **P99 Latency** | 2.078 ms |
| **Peak Throughput** | **642.4 FPS** |
| **Model Footprint** | ~23 MB (ONNX format) |
| **FER-2013 Test Accuracy** | **59.93%** (Human baseline: ~65%) |

---

## 📁 Repository Structure

```
facex/
├── configs/
│   └── default.yaml         # Configures paths, training params, and action maps
├── checkpoints/
│   ├── best_model.pth       # Best PyTorch training checkpoint
│   └── emotion_model.onnx   # Exported edge-optimized ONNX model
├── logs/                    # TensorBoard runs & fallback test captures
├── src/
│   └── facex/
│       ├── data/
│       │   ├── dataset.py   # PyTorch custom dataset loader
│       │   └── download.py  # Automated FER-2013 downloader
│       ├── models/
│       │   └── cnn.py       # PyTorch custom EmotionCNN model graph
│       ├── pipeline/
│       │   ├── train.py     # GPU-accelerated training pipeline
│       │   ├── export.py    # ONNX exporter & validation checker
│       │   ├── detector.py  # FaceDetector wrapper (Haar Cascades)
│       │   ├── classifier.py# EmotionClassifier ONNX wrapper class
│       │   └── inference.py # Live webcam capture & GUI overlay renderer
│       └── agents/
│           └── orchestrator.py # Temporal smoothing & shell command execution
└── tests/
    └── test_orchestrator.py # Unit tests for smoothing, dilution & cooldowns
```

---

## 🛠️ Getting Started & Usage

### 1. Environment Setup
Activate the environment and verify dependency availability:
```bash
.\venv\Scripts\activate
python verify_env.py
```

### 2. Run Latency Profiling
Measure model execution throughput on your CPU/GPU hardware:
```bash
$env:PYTHONPATH = "src"
python -m facex.pipeline.benchmark
```

### 3. Run Pipeline Verification (Dry Run)
Verify the pipeline works correctly by running face detection and ONNX emotion inference on a synthetic test image (requires no physical camera attached):
```bash
python -m facex.pipeline.inference --test-camera
```
*This outputs a verified rendering with overlays saved to `logs/test_webcam_output.jpg`.*

### 4. Run Live Webcam Companion
Launch the desktop companion using your physical webcam. Hold expressions for 3-5 seconds to see ambient companion transitions and command actions trigger:
```bash
python -m facex.pipeline.inference
```
*(Press `q` on the preview window or `Ctrl+C` in the terminal to exit cleanly).*

---

## 🔧 Configuring Custom Reactions
You can easily define your own shell commands for each emotional state transition by editing the `actions:` section in `configs/default.yaml`:
```yaml
actions:
  Happy: 'powershell -NoProfile -Command "Start-Process https://music.spotify.com"' # Opens music player
  Angry: 'powershell -NoProfile -Command "Set-SystemVolume -Mute"'                 # Mutes distractions
```
