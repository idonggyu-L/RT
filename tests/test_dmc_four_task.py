import numpy as np
import pytest

pytest.importorskip("mujoco")

from neuron_adaptation.dmc_four_task import FourTaskConfig, ResidualActionAdapter, TASKS, regime_schedule


def test_four_tasks_are_declared():
    assert len(TASKS) == 4
    assert len({task.key for task in TASKS}) == 4


def test_regime_schedule_has_all_five_segments():
    config = FourTaskConfig(horizon_steps=50, switch_steps=(10, 20, 30, 40))
    assert np.array_equal(regime_schedule(config)[[0, 10, 20, 30, 40]], np.arange(5))


def test_residual_feature_shape():
    adapter = object.__new__(ResidualActionAdapter)
    adapter.state_scale = np.ones(4); adapter.action_size = 2
    assert adapter.features(np.zeros(4), np.zeros(2)).shape == (7,)
