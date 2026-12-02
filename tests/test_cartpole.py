import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuron_adaptation.cartpole import (  # noqa: E402
    DEFAULT_REGIMES,
    AdExGatedRegimeFilter,
    CartPoleConfig,
    OnlineRegimeFilter,
    cartpole_transition,
    lqr_gain,
    regime_schedule,
)
from neuron_adaptation.transition_rl import (  # noqa: E402
    RLExperimentConfig,
    _scenario_schedule,
    policy_action,
    train_cem_policy,
)


class CartPoleTest(unittest.TestCase):
    def test_schedule_changes_at_configured_steps(self):
        config = CartPoleConfig(horizon_steps=40, switch_steps=(10, 20, 30))
        schedule = regime_schedule(config)
        self.assertTrue(np.all(schedule[:10] == 0))
        self.assertTrue(np.all(schedule[10:20] == 1))
        self.assertTrue(np.all(schedule[20:30] == 2))
        self.assertTrue(np.all(schedule[30:] == 3))

    def test_filter_identifies_transition_generator(self):
        config = CartPoleConfig(
            transition_noise_scale=(0.001, 0.01, 0.001, 0.01),
            hmm_stay_probability=0.90,
        )
        filter_ = OnlineRegimeFilter(DEFAULT_REGIMES, config)
        state = np.array([0.1, -0.2, 0.08, 0.25])
        action = 0.7
        true_index = 1
        next_state = cartpole_transition(
            state, action, DEFAULT_REGIMES[true_index], config
        )
        posterior = filter_.update(state, action, next_state)
        self.assertEqual(int(posterior.argmax()), true_index)
        self.assertGreater(posterior[true_index], 0.95)

    def test_all_regime_lqr_gains_are_finite(self):
        config = CartPoleConfig()
        for regime in DEFAULT_REGIMES:
            gain = lqr_gain(regime, config)
            self.assertEqual(gain.shape, (4,))
            self.assertTrue(np.all(np.isfinite(gain)))

    def test_adex_gate_opens_only_for_unresolved_surprise(self):
        config = CartPoleConfig()
        initial = np.array([1.0, 0.0, 0.0, 0.0])
        ambiguous = AdExGatedRegimeFilter(DEFAULT_REGIMES, config, initial)
        state = np.array([0.0, 0.0, 0.02, 0.0])
        next_state = cartpole_transition(
            state,
            0.0,
            DEFAULT_REGIMES[1],
            config,
            external_force_n=3.0,
        )
        ambiguous.update(state, 0.0, next_state)
        self.assertTrue(ambiguous.last_event)
        self.assertEqual(
            ambiguous.last_stay_probability,
            config.adex_event_stay_probability,
        )

        clear = AdExGatedRegimeFilter(DEFAULT_REGIMES, config, initial)
        state = np.array([0.1, -0.2, 0.08, 0.25])
        next_state = cartpole_transition(
            state, 0.7, DEFAULT_REGIMES[2], config
        )
        posterior = clear.update(state, 0.7, next_state)
        self.assertEqual(int(posterior.argmax()), 2)
        self.assertFalse(clear.last_event)

    def test_transition_and_impulse_scenarios_are_separable(self):
        config = CartPoleConfig(horizon_steps=40, switch_steps=(10, 20, 30))
        transition = _scenario_schedule("transition_only", config)
        disturbance = _scenario_schedule("impulse_only", config)
        self.assertEqual(int(transition[-1]), 3)
        self.assertTrue(np.all(disturbance == 0))

    def test_rl_policy_action_is_bounded(self):
        action = policy_action(np.array([10.0, -8.0, 40.0, 5.0]), np.ones(4))
        self.assertGreaterEqual(action, -1.0)
        self.assertLessEqual(action, 1.0)

    def test_small_cem_training_is_finite(self):
        config = CartPoleConfig(horizon_steps=30)
        experiment = RLExperimentConfig(
            training_horizon_steps=30,
            cem_iterations=2,
            cem_population=8,
            cem_rollouts_per_candidate=2,
        )
        weights, history = train_cem_policy("expert_0", config, experiment)
        self.assertTrue(np.all(np.isfinite(weights)))
        self.assertEqual(len(history), 2)


if __name__ == "__main__":
    unittest.main()
