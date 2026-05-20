# 🚀 Action Plan: The Edge-Native Empathic Desktop Agent

## 📌 Project Context

**What are we building?**
We are building a localized, emotionally intelligent desktop companion system that runs entirely on your local machine. It uses a standard webcam to continuously "read" the environment and classify your current state (e.g., deep work, frustrated, distracted) using a lightweight, custom-trained computer vision model. 

However, it does not just passively watch. The system actively responds by feeding this real-time visual context into an agentic workflow. When the vision model detects a state change, autonomous agents utilize MCP servers to trigger specific, helpful actions—such as adjusting smart lighting, muting notifications, or changing a music playlist—creating a responsive, ambient AI companion.

**Why are we building it?**
The core objective is to replicate the exact engineering challenges faced by consumer robotics companies like Ongo, proving you can move AI out of a Jupyter Notebook and into the real world. Specifically, this project demonstrates:

*   **Privacy and Edge Optimization:** By running inference locally using optimized formats like ONNX, no sensitive camera or audio data ever leaves the device. This ensures zero-latency reactions and strict user privacy, which are mandatory for in-home robotics.
*   **Agentic Orchestration:** It shows you know how to build the "nervous system" of a product, connecting raw perceptual data (vision/audio) to intelligent action layers using local LLMs and API routing.
*   **Bridging Infrastructure and Product Vision:** This architecture perfectly illustrates how to bridge the gap between complex technical infrastructure—like managing local memory constraints and optimizing model weights—and tangible business growth through an exceptional, empathy-driven user experience.

**The End Goal**
Ultimately, this is a targeted portfolio piece. It is designed to prove that you can own a machine learning stack end-to-end, prototype a complex system rapidly, and engineer AI products that interact naturally with humans in their physical space.

---

## 🗺️ Step-by-Step Execution Roadmap

This phased project plan takes you from setting up your initial data to deploying a live, real-time computer vision pipeline that triggers local actions.

### Phase 1: Environment & Dataset Preparation
*Establish the foundation and acquire the data needed to train your model.*

*   [x] **Step 1: Set up the workspace.** Create a new Python virtual environment. Install the core libraries: `torch` (or `tensorflow`), `opencv-python`, `numpy`, and `matplotlib`.
*   [x] **Step 2: Acquire the Dataset.** Download a public facial expression dataset like FER-2013 from Kaggle. This dataset contains thousands of 48x48 pixel grayscale images categorized into emotions (Happy, Sad, Angry, Neutral, etc.).
*   [x] **Step 3: Build the DataLoader.** Write a Python script to load these images, normalize the pixel values (scale them between 0 and 1), and split them into a training set (80%) and a validation set (20%).

### Phase 2: Offline Model Training
*Build and train a lightweight vision model small enough to run instantly on a local machine, which is critical for edge robotics.*

*   [x] **Step 1: Choose a Lightweight Architecture.** Instead of a massive model, build a small custom Convolutional Neural Network (CNN) or use a pre-trained MobileNetV2 tailored for low-power edge devices.
*   [x] **Step 2: Train the Model.** Run the training loop on your dataset. Track your accuracy and loss metrics.
*   [x] **Step 3: Export for Edge Inference.** Once the model is trained and validated, do not just save the standard weights. Export the model to an edge-optimized format like ONNX (`.onnx`) or TensorFlow Lite (`.tflite`). This proves you understand deployment constraints.

### Phase 3: Live Inference Pipeline (Webcam)
*Bridge the gap between offline training and real-world application using your live camera feed.*

*   [x] **Step 1: Initialize the Video Stream.** Write a new script using OpenCV (`cv2.VideoCapture(0)`) to pull live frames from your webcam.
*   [x] **Step 2: Face Detection.** Before you can classify an emotion, you must locate the face. Implement a fast face detector using OpenCV’s Haar Cascades or Google’s MediaPipe to draw a bounding box around your face in real-time.
*   [x] **Step 3: Crop and Preprocess.** Extract just the bounding box area from the live frame, convert it to grayscale (if your model requires it), and resize it to 48x48 pixels to match your training data.
*   [x] **Step 4: Real-Time Prediction.** Pass this processed face crop into your exported ONNX/TFLite model and display the predicted emotion as text above the bounding box on your live video feed.

### Phase 4: The Action & Orchestration Layer
*Make this a true engineering project by making the system react to visual data.*

*   [x] **Step 1: Implement State Smoothing.** Your webcam processes 30 frames per second. You don't want an action triggering every millisecond. Write logic that requires the model to detect a specific state (e.g., "Frustrated") consistently for 5 seconds before triggering.
*   [x] **Step 2: Connect the Agentic Brain.** Instead of just printing the result, pipe this processed state into an agentic framework. You can pass the visual context into a local LLM or use the state change to trigger an API call through one of your custom MCP servers.
*   [x] **Step 3: Execute the Action.** Have the agent execute a local command based on your mood—like playing a specific Spotify playlist, dimming smart lights, or sending an automated "Do Not Disturb" notification to your screen.

### Phase 5: Profiling & Portfolio Polish
*Prove to recruiters that your system is robust, fast, and engineered for the real world.*

*   [x] **Step 1: Measure Latency.** Add a frames-per-second (FPS) counter to your OpenCV feed. Ensure your edge model inference does not heavily lag the video stream.
*   [x] **Step 2: Refactor into Classes.** Structure your code properly. Create separate classes for the `FaceDetector`, the `EmotionClassifier`, and the `AgentOrchestrator` so the architecture is scalable and easy to read.
*   [x] **Step 3: Document the System.** Write a clean `README.md` explaining the architecture, how to run the ONNX model locally, and why this lightweight edge approach is perfect for robotics and privacy-first consumer tech.