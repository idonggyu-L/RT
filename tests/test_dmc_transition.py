import os
import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np


os.environ.setdefault("MUJOCO_GL", "disable")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuron_adaptation.dmc_transition import (  # noqa: E402
    DMCConfig,
    DMCExperimentConfig,
    DMC_REGIMES,
    build_dmc_model,
    dmc_balance_reward,
    dmc_regime_schedule,
    dmc_step,
    dmc_model_xml,
    state_from_data,
    set_data_state,
    train_dmc_policy,
)


class DMCTransitionTest(unittest.TestCase):
    def test_models_use_requested_dmc_parameters(self):
        for regime in DMC_REGIMES:
            model = build_dmc_model(regime)
            np.testing.assert_allclose(model.body_mass[1:], [regime.cart_mass, regime.pole_mass])
            self.assertAlmostEqual(float(model.geom_size[4, 1] * 2), regime.pole_length)
            self.assertAlmostEqual(float(model.actuator_gear[0, 0]), regime.actuator_gear)
            slider_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "slider")
            slider_dof = int(model.jnt_dofadr[slider_id])
            hinge_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hinge_1")
            hinge_dof = int(model.jnt_dofadr[hinge_id])
            self.assertAlmostEqual(
                float(model.dof_frictionloss[slider_dof]), regime.slider_frictionloss_n
            )
            self.assertAlmostEqual(
                float(model.dof_damping[slider_dof]), regime.slider_damping_ns_m
            )
            self.assertAlmostEqual(
                float(model.dof_damping[hinge_dof]), regime.hinge_damping_nms_rad
            )

    def test_transition_and_impulse_schedules_differ(self):
        config = DMCConfig(horizon_steps=50, switch_steps=(10, 20, 30, 40))
        transition = dmc_regime_schedule("transition_only", config)
        impulse = dmc_regime_schedule("impulse_only", config)
        self.assertEqual(int(transition[-1]), 4)
        self.assertTrue(np.all(impulse == 0))

    def test_high_friction_regime_changes_slider_transition(self):
        initial = np.array([0.02, 0.8, 0.01, 0.0])
        next_states = []
        for regime in (DMC_REGIMES[0], DMC_REGIMES[3]):
            model = build_dmc_model(regime)
            data = mujoco.MjData(model)
            set_data_state(model, data, initial)
            next_states.append(dmc_step(model, data, 0.0))
        self.assertGreater(abs(next_states[0][1] - next_states[1][1]), 1e-3)

    def test_nominal_step_and_reward_are_finite(self):
        model = build_dmc_model(DMC_REGIMES[0])
        data = mujoco.MjData(model)
        state = np.array([0.02, 0.0, 0.01, 0.0])
        set_data_state(model, data, state)
        next_state = dmc_step(model, data, 0.1)
        self.assertTrue(np.all(np.isfinite(next_state)))
        reward = dmc_balance_reward(next_state, 0.1)
        self.assertGreaterEqual(reward, 0.0)
        self.assertLessEqual(reward, 1.0)

    def test_reward_matches_official_dmc_balance_task(self):
        from dm_control.suite import cartpole

        xml, assets = dmc_model_xml(DMC_REGIMES[0])
        physics = cartpole.Physics.from_xml_string(xml, assets)
        physics.named.data.qpos["slider"] = 0.07
        physics.named.data.qpos["hinge_1"] = 0.03
        physics.named.data.qvel["slider"] = -0.04
        physics.named.data.qvel["hinge_1"] = 0.12
        physics.set_control([0.2])
        physics.forward()
        task = cartpole.Balance(swing_up=False, sparse=False, random=0)
        official = float(task.get_reward(physics))
        ours = dmc_balance_reward(state_from_data(physics.data.ptr), 0.2)
        self.assertAlmostEqual(official, ours, places=12)

    def test_tiny_cem_run_returns_finite_policy(self):
        config = DMCConfig()
        experiment = DMCExperimentConfig(
            training_horizon_steps=20,
            cem_iterations=2,
            cem_population=8,
            cem_rollouts_per_candidate=2,
        )
        weights, history = train_dmc_policy("expert_0", config, experiment)
        self.assertTrue(np.all(np.isfinite(weights)))
        self.assertEqual(len(history), 2)


if __name__ == "__main__":
    unittest.main()
