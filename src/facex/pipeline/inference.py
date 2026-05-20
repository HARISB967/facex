"""
FaceX — Real-Time Webcam Inference Pipeline

Handles OpenCV capture, frame mirroring, face detection coordinate retrieval,
emotion classification routing, temporal state smoothing updates,
and real-time HUD visual overlay rendering.
"""

import argparse
import time
from pathlib import Path
import cv2
import numpy as np
import yaml

from facex.pipeline.detector import FaceDetector
from facex.pipeline.classifier import EmotionClassifier
from facex.agents import AgentOrchestrator


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_inference(
    config_path: str,
    video_source: str | int = 0,
    test_camera: bool = False,
    output_image_path: str = None,
):
    """
    Run face detection and emotion classification pipeline on live webcam,
    a video file, or in test mode.
    """
    config = load_config(config_path)
    
    # Model parameters
    onnx_path = Path(config["paths"]["checkpoints"]) / "emotion_model.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(
            f"ONNX model not found at {onnx_path}. "
            "Please run `python -m facex.pipeline.export` first."
        )

    print("=" * 50)
    print("  FaceX -- Live Webcam Inference Pipeline")
    print("=" * 50)
    
    # Initialize components
    classifier = EmotionClassifier(str(onnx_path), config)
    detector = FaceDetector(
        method=config["face_detection"]["method"],
        min_detection_confidence=config["face_detection"]["min_detection_confidence"]
    )
    orchestrator = AgentOrchestrator(config)

    # Test camera / dry run mode (uses dummy frame instead of camera capture)
    if test_camera:
        print("\n[TEST MODE] Creating dummy image to test pipeline...")
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Draw a face circle
        cv2.circle(dummy_frame, (320, 240), 100, (200, 200, 200), -1)
        # Draw eyes
        cv2.circle(dummy_frame, (280, 210), 10, (50, 50, 50), -1)
        cv2.circle(dummy_frame, (360, 210), 10, (50, 50, 50), -1)
        # Draw mouth (neutral line)
        cv2.line(dummy_frame, (280, 280), (360, 280), (50, 50, 50), 5)
        
        # Test detection
        faces = detector.detect_faces(dummy_frame)
        print(f"  Faces detected: {len(faces)}")
        
        for idx, (x, y, w, h, conf) in enumerate(faces):
            crop = dummy_frame[y : y + h, x : x + w]
            pred_label, pred_prob = classifier.predict(crop)
            
            # Feed state update to orchestrator (simulate stabilization in test mode)
            smoothed_state = "Neutral"
            for _ in range(10):
                smoothed_state = orchestrator.update_state(pred_label, pred_prob)
            
            print(f"  Face {idx+1}: Box({x},{y},{w},{h}) -> Emotion: {pred_label} ({pred_prob*100.0:.1f}%) [Smoothed: {smoothed_state}]")
            
            # Draw overlay
            cv2.rectangle(dummy_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                dummy_frame,
                f"{pred_label} ({pred_prob*100.0:.0f}%)",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            
        if output_image_path:
            cv2.imwrite(output_image_path, dummy_frame)
            print(f"  Saved test output frame to {output_image_path}")
            
        detector.close()
        print("=" * 50)
        return

    # Start Video Stream
    print(f"\nOpening video source: {video_source}")
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"  [ERROR] Could not open video source: {video_source}")
        print("  Falling back to test mode with dummy image...")
        run_inference(config_path, test_camera=True, output_image_path="logs/test_webcam_fallback.jpg")
        return

    prev_time = time.time()
    
    print("\nRunning webcam loop. Press 'q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("  [WARN] Failed to read frame from video stream. Exiting.")
                break

            # Mirror frame for intuitive webcam view
            frame = cv2.flip(frame, 1)

            # 1. Detect faces
            faces = detector.detect_faces(frame)

            primary_face_label = None
            primary_face_prob = 0.0

            # 2. Process each detected face
            for x, y, w, h, conf in faces:
                # Crop
                face_crop = frame[y : y + h, x : x + w]
                if face_crop.size == 0:
                    continue

                # Predict
                pred_label, pred_prob = classifier.predict(face_crop)

                if primary_face_label is None:
                    primary_face_label = pred_label
                    primary_face_prob = pred_prob

                # Draw bounding box (custom colors per emotion)
                color = (0, 255, 0) # Green for neutral/happy
                if pred_label in ("Angry", "Disgust"):
                    color = (0, 0, 255) # Red
                elif pred_label in ("Fear", "Sad"):
                    color = (255, 0, 0) # Blue
                elif pred_label == "Surprise":
                    color = (0, 255, 255) # Yellow

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                
                # Label overlay
                label_text = f"{pred_label} ({pred_prob*100.0:.0f}%)"
                cv2.putText(
                    frame,
                    label_text,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            # Update orchestrator state
            if primary_face_label is not None:
                smoothed_state = orchestrator.update_state(primary_face_label, primary_face_prob)
            else:
                # Decay history window when user is away from camera
                smoothed_state = orchestrator.update_state("Neutral", 0.0)

            # Calculate FPS
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time)
            prev_time = curr_time

            # Overlay FPS
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            # Overlay Smoothed Companion State
            cv2.putText(
                frame,
                f"Companion State: {smoothed_state}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            # Overlay Average ONNX Latency
            avg_latency = classifier.get_average_latency_ms()
            cv2.putText(
                frame,
                f"Model Latency: {avg_latency:.1f}ms",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            # Render frame
            cv2.imshow("FaceX - Emotion Recognition Companion", frame)

            # Press 'q' to break the loop
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
                
    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting.")
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        print("  Resources released.")
        print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run live webcam inference pipeline")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Path to config file"
    )
    parser.add_argument(
        "--source", default=0, help="Camera index or video file path (default: 0)"
    )
    parser.add_argument(
        "--test-camera", action="store_true", help="Run in test mode on synthetic image"
    )
    parser.add_argument(
        "--output-test-image", type=str, default="logs/test_webcam_output.jpg", help="Output path for test mode image"
    )
    args = parser.parse_args()

    # If source is digit, convert to int
    source = args.source
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    run_inference(args.config, source, args.test_camera, args.output_test_image)
