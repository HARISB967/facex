"""
FaceX — Orchestrator Unit Tests

Verifies the state smoothing window logic, temporal threshold transition,
cooldown mechanics, and default shell command mapping actions.
"""

import time
import unittest

from facex.agents.orchestrator import AgentOrchestrator


class TestAgentOrchestrator(unittest.TestCase):
    """Test suite for validating AgentOrchestrator behaviour."""

    def setUp(self):
        # Sample configuration mimicking default.yaml structure
        self.config = {
            "inference": {
                "state_smoothing_window": 1,  # Short window for testing
                "confidence_threshold": 0.5,
            },
            "actions": {
                "Happy": "echo HappyAction",
                "Sad": "echo SadAction",
            },
        }
        self.orchestrator = AgentOrchestrator(self.config)

    def test_initial_state(self):
        """Orchestrator should start with Neutral as default state."""
        self.assertEqual(self.orchestrator.current_smoothed_state, "Neutral")
        self.assertEqual(self.orchestrator.current_raw_state, "Neutral")

    def test_state_smoothing_transitions(self):
        """Verify that state only transitions if it exceeds agreement ratio (70%)."""
        # 1. Update with Happy at high confidence (should not trigger yet, as it's the first step)
        state = self.orchestrator.update_state("Happy", 0.9)
        # With only 1 item in queue, it is 100% agreement, so it transitions!
        self.assertEqual(state, "Happy")

        # 2. Add some Neutrals to dilute the agreement ratio
        self.orchestrator.update_state("Neutral", 0.8)
        self.orchestrator.update_state("Neutral", 0.8)
        # History queue: Happy (1), Neutral (2). Agreement: Neutral is 2/3 (66%).
        # Below 70%, so state should stay Happy (no transition)
        self.assertEqual(self.orchestrator.current_smoothed_state, "Happy")

        # 3. Add one more Neutral to hit 3/4 (75% agreement)
        state = self.orchestrator.update_state("Neutral", 0.8)
        self.assertEqual(state, "Neutral")

    def test_confidence_threshold_filtering(self):
        """Predictions below confidence_threshold should be ignored and not affect queue."""
        # Current state is Neutral
        # Feed Happy with low confidence (0.1)
        self.orchestrator.update_state("Happy", 0.1)
        # The history queue should be empty (or not contain Happy) because of low confidence
        self.assertEqual(self.orchestrator.current_smoothed_state, "Neutral")

    def test_cooldown_mechanics(self):
        """Actions should not fire multiple times within the cooldown window."""
        self.orchestrator.last_action_time = time.time() - 2.0  # Set last action to 2s ago
        self.orchestrator.action_cooldown_sec = 5.0  # Cooldown is 5s
        
        # Manually trigger a transition
        self.orchestrator.current_smoothed_state = "Neutral"
        self.orchestrator._handle_state_transition("Happy")
        
        # Last triggered state should NOT be Happy because cooldown active
        self.assertNotEqual(self.orchestrator.last_triggered_state, "Happy")

        # Advance time manually past cooldown
        self.orchestrator.last_action_time = time.time() - 6.0
        self.orchestrator._handle_state_transition("Happy")
        # Now it should trigger successfully
        self.assertEqual(self.orchestrator.last_triggered_state, "Happy")


if __name__ == "__main__":
    unittest.main()
