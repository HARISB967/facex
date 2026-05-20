"""
FaceX — Agentic Orchestration Layer

Handles temporal smoothing of recognized emotions and maps stable transitions
to customized actions (Windows Toast Notifications, web browser triggers, etc.).
"""

import collections
import logging
import os
import subprocess
import time
from typing import Dict, Any

logger = logging.getLogger(__name__)


class AgentOrchestrator:
    """
    Manages emotional state smoothing over a temporal window and triggers
    pre-configured shell actions upon state transitions.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Inference settings
        inf_cfg = config.get("inference", {})
        self.window_size_sec = inf_cfg.get("state_smoothing_window", 3)
        self.confidence_threshold = inf_cfg.get("confidence_threshold", 0.6)
        self.min_agreement_ratio = 0.70  # Require 70% agreement in window to transition
        
        # History queue: stores (timestamp, emotion_label)
        self.history = collections.deque()
        
        # States
        self.current_raw_state = "Neutral"
        self.current_smoothed_state = "Neutral"
        self.last_triggered_state = "Neutral"
        
        # Cooldown management: prevent spamming actions too quickly
        self.last_action_time = 0.0
        self.action_cooldown_sec = 5.0

        # Action command mapping
        self.actions_map = config.get("actions", {})
        
        print(f"  --> [OK] Initialized AgentOrchestrator:")
        print(f"      Smoothing Window: {self.window_size_sec}s")
        print(f"      Confidence Thresh: {self.confidence_threshold}")
        print(f"      Min Agreement:    {self.min_agreement_ratio * 100:.0f}%")

    def update_state(self, emotion: str, confidence: float) -> str:
        """
        Record a new raw prediction and calculate the smoothed emotion state.

        Args:
            emotion: Emotion class name
            confidence: Probability score [0.0, 1.0]

        Returns:
            The currently active smoothed emotional state.
        """
        now = time.time()
        self.current_raw_state = emotion

        # Only add to history if classification confidence exceeds threshold
        if confidence >= self.confidence_threshold:
            self.history.append((now, emotion))

        # 1. Clean up history older than our window size
        cutoff = now - self.window_size_sec
        while self.history and self.history[0][0] < cutoff:
            self.history.popleft()

        # 2. Determine smoothed state if we have enough history
        if self.history:
            counts = collections.Counter(em for _, em in self.history)
            dominant_emotion, count = counts.most_common(1)[0]
            agreement_ratio = count / len(self.history)

            # Transition state if agreement is high enough
            if agreement_ratio >= self.min_agreement_ratio:
                if dominant_emotion != self.current_smoothed_state:
                    self.current_smoothed_state = dominant_emotion
                    self._handle_state_transition(dominant_emotion)

        return self.current_smoothed_state

    def _handle_state_transition(self, new_state: str):
        """Called when the smoothed state changes to trigger actions."""
        now = time.time()
        print(f"\n[TRANSITION] Emotion stabilized to: >>> {new_state} <<<")
        
        # Check cooldown
        if now - self.last_action_time < self.action_cooldown_sec:
            print(f"  [COOLDOWN] Action suppressed (cooldown active).")
            return

        self.last_action_time = now
        self.last_triggered_state = new_state

        # Trigger configured action
        action_cmd = self.actions_map.get(new_state)
        if action_cmd:
            self._execute_action_command(new_state, action_cmd)
        else:
            # Default action helper if no command is specified in config
            self._execute_default_action(new_state)

    def _execute_action_command(self, emotion: str, command: str):
        """Execute a configured shell command using subprocess."""
        print(f"  [ACTION] Executing command for '{emotion}': {command}")
        try:
            # Run asynchronously so we don't freeze the camera thread
            subprocess.Popen(command, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            logger.error(f"Failed to execute command: {e}")

    def _execute_default_action(self, emotion: str):
        """Default notifications for emotions if no command is defined."""
        if emotion == "Happy":
            self.send_toast_notification(
                "FaceX Companion", "Keep up the awesome energy! You're doing great! 🚀"
            )
        elif emotion == "Sad":
            self.send_toast_notification(
                "FaceX Companion", "Hey, everything's going to be okay. Take a small break. ☕"
            )
        elif emotion == "Angry":
            self.send_toast_notification(
                "FaceX Companion", "Take a deep breath. Let's step back for a moment and relax. ☕"
            )
        elif emotion == "Fear":
            self.send_toast_notification(
                "FaceX Companion", "Everything is under control. Take a slow, deep breath. 🕊️"
            )
        elif emotion == "Surprise":
            self.send_toast_notification(
                "FaceX Companion", "Oh! Did something interesting happen? 😮"
            )
        elif emotion == "Disgust":
            self.send_toast_notification(
                "FaceX Companion", "Noticing some discomfort. Let's reset our workspace. 🧹"
            )

    def send_toast_notification(self, title: str, message: str):
        """Sends a native Windows Toast notification using PowerShell."""
        print(f"  [NOTIFY] {title}: {message}")
        
        script_dir = os.path.dirname(os.path.abspath(__file__))
        script_path = os.path.join(script_dir, "notify_toast.ps1")
        
        try:
            # Run PowerShell script silently in background
            cmd = [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                script_path,
                "-Title",
                title,
                "-Message",
                message,
            ]
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            logger.warning(f"Failed to display system notification: {e}")
