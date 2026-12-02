import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuron_adaptation.continual_arbitration import (  # noqa: E402
    AdExTTTGate,
    BayesianReliability,
    CUSUMChangeDetector,
    DynamicBayesianArbitrator,
    PageHinkleyChangeDetector,
    TwoTimescaleAdapter,
)


class ContinualArbitrationTest(unittest.TestCase):
    def test_zero_prediction_errors_raise_bayesian_reliability(self):
        reliable = BayesianReliability(tolerance=0.5, forgetting=1.0)
        unreliable = BayesianReliability(tolerance=0.5, forgetting=1.0)
        for _ in range(30):
            reliable.update(0.0)
            unreliable.update(2.0)
        self.assertGreater(
            reliable.zero_error_reliability(), unreliable.zero_error_reliability()
        )

    def test_dirichlet_posterior_matches_supplement_equations(self):
        estimator = BayesianReliability(tolerance=0.5, forgetting=1.0)
        for prediction_error in (0.0, 0.1, -1.0, 1.0):
            estimator.update(prediction_error)
        np.testing.assert_allclose(estimator.posterior, [3.0, 2.0, 2.0])
        mean, variance = estimator.mean_and_variance()
        np.testing.assert_allclose(mean, np.array([3.0, 2.0, 2.0]) / 7.0)
        np.testing.assert_allclose(
            variance,
            np.array([3.0 * 4.0, 2.0 * 5.0, 2.0 * 5.0]) / (7.0**2 * 8.0),
        )

    def test_adex_accumulates_modest_surprise_and_opens_recovery(self):
        gate = AdExTTTGate()
        states = [gate.step(0.75) for _ in range(12)]
        self.assertTrue(any(state.spike for state in states))
        self.assertTrue(any(state.recovery_active for state in states))

    def test_classical_detectors_ignore_baseline_and_detect_mean_shift(self):
        detectors = (
            CUSUMChangeDetector(reference_value=0.3, threshold=4.0),
            PageHinkleyChangeDetector(delta=0.05, threshold=3.0),
        )
        for detector in detectors:
            self.assertFalse(any(detector.step(0.12) for _ in range(40)))
            self.assertTrue(any(detector.step(0.70) for _ in range(40)))

    def test_dynamic_arbitrator_moves_toward_better_adapted_predictor(self):
        arbitrator = DynamicBayesianArbitrator()
        for _ in range(80):
            arbitrator.update(base_prediction_error=3.0, adapted_prediction_error=0.0)
        self.assertGreater(arbitrator.adapted_probability, 0.8)

    def test_paper_boundary_rates_and_probability_mass_flow(self):
        arbitrator = DynamicBayesianArbitrator()
        # Force reliability chi=1 to verify the printed boundary condition.
        arbitrator.base_reliability.zero_error_reliability = lambda normalized=True: 1.0
        arbitrator.adapted_reliability.zero_error_reliability = lambda normalized=True: 1.0
        alpha, beta = arbitrator.transition_rates()
        self.assertAlmostEqual(alpha, 0.10)
        self.assertAlmostEqual(beta, 0.01)
        arbitrator.adapted_probability = 0.25
        expected = 0.25 + 0.10 * 0.75 - 0.01 * 0.25
        arbitrator.update(0.0, 0.0)
        self.assertAlmostEqual(arbitrator.adapted_probability, expected)

    def test_action_blend_is_causal_and_bounded_by_current_weight(self):
        adapter = TwoTimescaleAdapter()
        before = adapter.action(-1.0, 1.0)
        self.assertAlmostEqual(before, -1.0)
        decision = adapter.observe(3.0, 0.0, normalized_surprise=3.0)
        after = adapter.action(-1.0, 1.0)
        self.assertTrue(decision.recovery_active)
        self.assertGreaterEqual(decision.adapted_control_weight, 0.75)
        self.assertGreater(after, 0.0)

    def test_vector_action_blending(self):
        adapter = TwoTimescaleAdapter()
        adapter.arbitrator.adapted_probability = 0.25
        action = adapter.action(np.array([0.0, 1.0]), np.array([1.0, -1.0]))
        np.testing.assert_allclose(action, [0.25, 0.5])


if __name__ == "__main__":
    unittest.main()
