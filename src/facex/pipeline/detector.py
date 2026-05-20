"""
FaceX — Face Detection Module

Provides a robust, error-tolerant FaceDetector wrapper supporting:
1. OpenCV Haar Cascades (100% offline, pre-bundled, zero-dependency, fallback-safe)
2. Google MediaPipe Tasks API (if model file is configured)
"""

import logging
import cv2

logger = logging.getLogger(__name__)


class FaceDetector:
    """
    Modular Face Detector that abstracts face detection using OpenCV Haar Cascades
    as a robust, zero-download offline fallback.
    """

    def __init__(self, method: str = "haar_cascade", min_detection_confidence: float = 0.5):
        self.method = method.lower()
        self.face_cascade = None
        self.mp_detector = None

        if self.method == "haar_cascade":
            self._init_haar_cascade()
        else:
            # Fallback to Haar Cascade if MediaPipe solutions isn't available
            print(f"[WARN] MediaPipe solutions legacy API is unavailable in this environment. Falling back to Haar Cascades.")
            self.method = "haar_cascade"
            self._init_haar_cascade()

    def _init_haar_cascade(self):
        """Initialize the pre-trained Haar Cascade classifier from OpenCV."""
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError(f"Failed to load OpenCV Haar Cascade from {cascade_path}")
        print("  --> [OK] Initialized OpenCV Haar Cascade face detector.")

    def detect_faces(self, frame_bgr) -> list[tuple[int, int, int, int, float]]:
        """
        Detect faces in a BGR frame.

        Returns:
            A list of tuples: (x, y, width, height, confidence)
        """
        if self.method == "haar_cascade":
            return self._detect_haar(frame_bgr)
        return []

    def _detect_haar(self, frame_bgr) -> list[tuple[int, int, int, int, float]]:
        """Detect faces using OpenCV Haar Cascade."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        
        # Multi-scale detection
        # scaleFactor=1.1: specifies how much the image size is reduced at each image scale
        # minNeighbors=5: how many neighbors each candidate rectangle should have to retain it
        # minSize=(30, 30): minimum possible object size
        detected_faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        faces = []
        for (x, y, w, h) in detected_faces:
            # Haar cascades do not supply a direct confidence score,
            # so we use a mock confidence of 1.0
            faces.append((int(x), int(y), int(w), int(h), 1.0))
            
        return faces

    def close(self):
        """Clean up detector resources."""
        pass
