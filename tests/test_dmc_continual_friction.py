import os
import sys
import unittest
from pathlib import Path

import numpy as np


os.environ.setdefault("MUJOCO_GL", "disable")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuron_adaptation.dmc_continual_friction import (  # noqa: E402
    ContinualFrictionConfig,
    FRICTION_REGIMES,
    ResidualDynamicsTTT,
    friction_schedule,
    simulate_friction_episode,
)
from neuron_adaptation.dmc_transition import build_dmc_model  # noqa: E402


class DMCContinualFrictionTest(unittest.TestCase):
    def test_friction_schedule_returns_to_nominal(self):
        config = ContinualFrictionConfig(horizon_steps=50, switch_steps=(10, 20, 30, 40))
        schedule = friction_schedule(config)
        np.testing.assert_array_equal(schedule[[0, 10, 20, 30, 40]], [0, 1, 2, 1, 0])

    def test_residual_adapter_starts_at_nominal_prediction(self):
        model = build_dmc_model(FRICTION_REGIMES[0])
        adapter = ResidualDynamicsTTT(model)
        state = np.array([0.02, 0.01, 0.015, -0.02])
        np.testing.assert_allclose(
            adapter.prediction(state, 0.1), adapter.nominal_prediction(state, 0.1)
        )

    def test_short_episode_is_finite_and_causal(self):
        config = ContinualFrictionConfig(
            horizon_steps=30,
            switch_steps=(6, 12, 18, 24),
            episodes=1,
        )
        policy = np.array([-2.3, -2.7, -10.7, -3.7])
        trajectory = simulate_friction_episode("AdEx+Bayes-TTT", 123, policy, config)
        self.assertEqual(len(trajectory), 30)
        self.assertTrue(np.all(np.isfinite(trajectory["reward"])))
        self.assertEqual(float(trajectory.iloc[0]["adapted_control_weight"]), 0.0)


if __name__ == "__main__":
    unittest.main()
