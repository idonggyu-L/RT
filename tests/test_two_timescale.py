import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("dm_control")

from neuron_adaptation.two_timescale import (
    AdExMotorPopulation,
    HabitPolicy,
    HabitRewardExpectation,
    StreamConfig,
    make_arbitrator,
)


def test_adex_is_silent_without_error():
    population = AdExMotorPopulation(n_channels=2)
    for _ in range(200):
        population.step(np.zeros(2))
    assert population.last_spikes.sum() == 0
    assert np.allclose(population.output, 0.0)


def test_adex_output_opposes_action_error():
    population = AdExMotorPopulation(n_channels=1)
    for _ in range(20):
        population.step(np.array([0.3]))  # world adds +0.3 -> compensate negatively
    assert population.output[0] < 0
    population = AdExMotorPopulation(n_channels=1)
    for _ in range(20):
        population.step(np.array([-0.3]))
    assert population.output[0] > 0


def test_spike_frequency_adaptation_makes_response_transient():
    with_sfa = AdExMotorPopulation(n_channels=1)
    without_sfa = AdExMotorPopulation(n_channels=1, spike_increment=0.0)
    early, late = [], []
    for step in range(600):
        with_sfa.step(np.array([0.3]))
        without_sfa.step(np.array([0.3]))
        if step < 20:
            early.append(with_sfa.last_spikes.sum())
        if step >= 580:
            late.append((with_sfa.last_spikes.sum(), without_sfa.last_spikes.sum()))
    late = np.array(late)
    assert np.mean(early) > late[:, 0].mean()
    assert late[:, 1].mean() > late[:, 0].mean()


def test_arbitration_prefers_habit_when_both_systems_are_reliable():
    arbitrator = make_arbitrator(StreamConfig(), mf_tolerance=0.1, mb_tolerance=1.0)
    for _ in range(1000):
        arbitrator.update(0.0, 0.0)
    assert arbitrator.adapted_probability < 0.2


def test_arbitration_moves_to_model_based_after_persistent_rpe():
    arbitrator = make_arbitrator(StreamConfig(), mf_tolerance=0.1, mb_tolerance=1.0)
    for _ in range(1000):
        arbitrator.update(0.0, 0.0)
    nominal = arbitrator.adapted_probability
    for _ in range(600):
        arbitrator.update(-0.5, 0.0)  # habit outcomes worse than expected, model accurate
    assert arbitrator.adapted_probability > nominal + 0.3


def test_trial_rpe_is_zero_at_habitual_reward_rate():
    expectation = HabitRewardExpectation()
    rpes = expectation.fit(np.full(100, 0.8))
    assert np.allclose(rpes, 0.0)
    for _ in range(50):
        rpe = expectation.rpe(0.4)
    assert rpe < -0.3


def test_gated_consolidation_ignores_failed_outcomes():
    habit = HabitPolicy(state_scale=np.ones(4), action_size=1, learning_rate=1e-2)
    state, base = np.zeros(4), np.array([0.2])
    habit.consolidate(state, base, base, np.array([0.8]), gate=0.0)
    assert np.allclose(habit.weights, 0.0)
    for _ in range(500):
        habit.consolidate(state, base, habit.action(state, base), np.array([0.8]), gate=1.0)
    assert abs(habit.action(state, base)[0] - 0.8) < 0.05


def _memory_fixture():
    import copy
    from neuron_adaptation.two_timescale import (
        TASK_BY_KEY, ContextMemory, ContextSlot, ResidualWorldModel,
    )
    setup = TASK_BY_KEY["point_mass_track"]
    config = StreamConfig()

    def model():
        return ResidualWorldModel(setup.state_scale, setup.error_scale, 2)

    arbitrator = make_arbitrator(config, 0.1, 1.0)
    nominal = ContextSlot(model(), HabitPolicy(setup.state_scale, 2, 0.0), arbitrator,
                          plastic=False, created_step=0, noise=0.1)
    factory = lambda template, step: ContextSlot(model(), HabitPolicy(setup.state_scale, 2, 0.0),
                                                 copy.deepcopy(template.arbitrator), plastic=True, created_step=step)
    return setup, ContextMemory(nominal, factory, config)


def test_context_memory_creates_slot_only_for_unexplained_dynamics():
    setup, memory = _memory_fixture()
    state, action, nominal_next = np.zeros(4), np.zeros(2), np.zeros(4)
    offset = 2.0 * np.asarray(setup.error_scale)  # 2 error-scale units: novel context
    for step in range(400):
        memory.observe(step, state, action, nominal_next, nominal_next, setup)
    assert len(memory.slots) == 1 and memory.active == 0
    created_at = None
    for step in range(400, 500):
        if memory.observe(step, state, action, nominal_next + offset, nominal_next, setup) and created_at is None:
            created_at = step
    assert len(memory.slots) == 2 and memory.active == 1
    assert created_at - 400 < 30


def test_context_memory_recalls_a_learned_slot():
    setup, memory = _memory_fixture()
    state, action, nominal_next = np.zeros(4), np.zeros(2), np.zeros(4)
    offset = 2.0 * np.asarray(setup.error_scale)
    step = 0
    for _ in range(100):
        memory.observe(step, state, action, nominal_next + offset, nominal_next, setup); step += 1
    learned = memory.slots[1]
    for _ in range(50):  # the active slot learns the new dynamics
        learned.model.update(state, action, offset)
    for _ in range(400):  # washout: nominal dynamics -> back to slot 0, no new slot
        memory.observe(step, state, action, nominal_next, nominal_next, setup); step += 1
    assert memory.active == 0 and len(memory.slots) == 2
    latency = None
    for k in range(50):  # recurrence of the learned context
        memory.observe(step, state, action, nominal_next + offset, nominal_next, setup); step += 1
        if memory.active == 1 and latency is None:
            latency = k
    assert latency is not None and latency < 10
    assert len(memory.slots) == 2
