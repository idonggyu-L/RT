"""Two-timescale transition adaptation in DMC.

Short-term (neural): an AdEx motor population sits on every actuator channel.
Its spikes integrate the action-space transition error directly into the motor
command.  No gradients, no stored model.  Spike-frequency adaptation (the AdEx
adaptation current ``w``) and the decay of the motor trace make this
compensation fast but transient.

Long-term (cognitive): Lee, Shimojo & O'Doherty (2014)-style arbitration
between a model-free habit (frozen nominal policy + slowly consolidated
residual) and a model-based controller (online-learned forward model used for
inverse control).  MB reliability comes from state prediction errors (SPE),
MF reliability from reward prediction errors (RPE), both via a discounted
Dirichlet posterior, and control mass flows with
``dp_MB/dt = alpha(chi_MF)(1 - p_MB) - beta(chi_MB) p_MB``.
Habit consolidation slowly distils the executed command into the MF residual.

Every ablation shares the same base policy, model class and perturbations; the
only difference is which of the two paths are switched on.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
from dm_control import suite

from .continual_arbitration import BayesianReliability, DynamicBayesianArbitrator
from .dmc_four_task import _cartpole_policy
from .dmc_transition import dmc_policy_action


# --------------------------------------------------------------------------
# Tasks and perturbations
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskSetup:
    key: str
    domain: str
    task: str
    state_scale: tuple[float, ...]
    error_scale: tuple[float, ...]
    wind_body: str
    wind_force: float
    damping_add: tuple[float, ...]
    frictionloss_add: tuple[float, ...]
    mass_scale: float
    gain_scale: float
    excitation: float = 0.0
    target_amplitude: float = 0.0
    target_period_steps: int = 200
    tracking_gains: tuple[float, float] = (20.0, 2.0)
    reward_sigma: float = 0.05


TASKS = (
    TaskSetup(
        "point_mass_track", "point_mass", "easy",
        (.3, .3, 1, 1), (4e-5, 4e-5, 1.5e-3, 1.5e-3),
        wind_body="pointmass", wind_force=0.05,
        damping_add=(1.5, 1.5), frictionloss_add=(0.0, 0.0),
        mass_scale=6.0, gain_scale=0.4,
        target_amplitude=0.04, target_period_steps=500,
        tracking_gains=(16.0, 8.0), reward_sigma=0.01,
    ),
    TaskSetup(
        "reacher_track", "reacher", "easy",
        (3.2, 3.2, 5, 5), (5e-4, 5e-4, 2e-2, 2e-2),
        wind_body="finger", wind_force=0.015,
        damping_add=(0.01, 0.01), frictionloss_add=(0.0, 0.0),
        mass_scale=4.0, gain_scale=0.5,
        target_amplitude=0.05, target_period_steps=150,
        tracking_gains=(16.0, 8.0), reward_sigma=0.02,
    ),
)
TASK_BY_KEY = {task.key: task for task in TASKS}

FAMILIES = ("wind", "friction", "mass", "gain")


def _body_id(model, name: str) -> int:
    return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))


class World:
    """Applies hidden transition changes to the live environment physics."""

    def __init__(self, env, setup: TaskSetup) -> None:
        self.env = env
        self.setup = setup
        model = env.physics.model.ptr
        self.nominal = {name: getattr(model, name).copy() for name in (
            "body_mass", "body_inertia", "dof_damping", "dof_frictionloss", "actuator_gear",
        )}
        self.wind_id = _body_id(model, setup.wind_body)
        self.active: frozenset[str] = frozenset()

    def set_active(self, active: frozenset[str]) -> None:
        params = active - {"wind"}
        if params == (self.active - {"wind"}):
            self.active = active
            return
        physics = self.env.physics
        model, data = physics.model.ptr, physics.data.ptr
        live = np.asarray(physics.get_state()).copy()
        s, n = self.setup, self.nominal
        mass = s.mass_scale if "mass" in params else 1.0
        model.body_mass[:] = n["body_mass"] * mass
        model.body_inertia[:] = n["body_inertia"] * mass
        friction = "friction" in params
        model.dof_damping[:] = n["dof_damping"] + (np.asarray(s.damping_add) if friction else 0.0)
        model.dof_frictionloss[:] = n["dof_frictionloss"] + (np.asarray(s.frictionloss_add) if friction else 0.0)
        model.actuator_gear[:] = n["actuator_gear"] * (s.gain_scale if "gain" in params else 1.0)
        mujoco.mj_setConst(model, data)
        physics.set_state(live)
        mujoco.mj_forward(model, data)
        self.active = active

    def apply_forces(self, excitation: np.ndarray) -> None:
        data = self.env.physics.data.ptr
        data.xfrc_applied[:] = 0.0
        if "wind" in self.active:
            data.xfrc_applied[self.wind_id, 0] = self.setup.wind_force
        data.qfrc_applied[:] = excitation


def excitation_force(setup: TaskSetup, step: int, nv: int) -> np.ndarray:
    """Known probing force (applied to both world and nominal model)."""
    if setup.excitation <= 0.0:
        return np.zeros(nv)
    if setup.domain == "cartpole":
        return setup.excitation * np.array([np.sin(.11 * step) + .5 * np.sin(.037 * step), 0.0])
    return setup.excitation * np.array([np.sin(.11 * step), np.cos(.13 * step)])[:nv]


def target_position(setup: TaskSetup, step: int, center: np.ndarray) -> np.ndarray:
    """Figure-eight target trajectory (tracking variant of point_mass/reacher)."""
    phase = 2 * np.pi * step / setup.target_period_steps
    return center + setup.target_amplitude * np.array([np.sin(phase), 0.5 * np.sin(2 * phase)])


def set_target(physics, position: np.ndarray) -> None:
    if "target" in physics.named.model.geom_pos.axes.row.names:
        physics.named.model.geom_pos["target"][:2] = position


def tracking_error(physics, setup: TaskSetup, target: np.ndarray) -> np.ndarray:
    if setup.domain == "cartpole":
        q = np.asarray(physics.data.qpos)
        # cart position error plus pole tilt (rad, scaled to comparable size)
        return np.array([q[0] - target[0], 0.25 * q[1]])
    if setup.domain == "point_mass":
        return np.asarray(physics.data.qpos) - target
    if setup.domain == "reacher":
        return np.asarray(physics.named.data.geom_xpos["finger"][:2]) - target
    raise ValueError(setup.key)


def tracking_reward(physics, setup: TaskSetup, target: np.ndarray) -> float:
    """Smooth tracking reward used for RPE and evaluation (DMC reward is too coarse)."""
    error = tracking_error(physics, setup, target)
    return float(np.exp(-0.5 * float(error @ error) / setup.reward_sigma ** 2))


class TrackingController:
    """Frozen nominal habit (identical across all ablations).

    CartPole: the pre-trained linear balance policy tracking a cart reference.
    Point mass / reacher: computed-torque tracking designed on the *nominal*
    model (desired task-space acceleration -> nominal one-step inverse).  It is
    optimal for nominal dynamics and never sees the hidden regime.
    """

    def __init__(self, setup: TaskSetup, root: Path) -> None:
        self.setup = setup
        self.cartpole_weights = _cartpole_policy(root) if setup.domain == "cartpole" else None

    def action(self, physics, step: int, center: np.ndarray, nominal: "NominalModel", action_size: int, dt: float) -> np.ndarray:
        q, v = np.asarray(physics.data.qpos), np.asarray(physics.data.qvel)
        target = target_position(self.setup, step, center)
        if self.setup.domain == "cartpole":
            error = np.array([q[0] - target[0], v[0], q[1], v[1]])
            return np.array([dmc_policy_action(self.cartpole_weights, error)])
        kp, kd = self.setup.tracking_gains
        target_next = target_position(self.setup, step + 1, center)
        target_prev = target_position(self.setup, step - 1, center)
        target_velocity = (target_next - target_prev) / (2 * dt)
        target_acceleration = (target_next - 2 * target + target_prev) / dt ** 2
        if self.setup.domain == "point_mass":
            position, velocity, jac = q, v, np.eye(2)
        else:
            model, data = physics.model.ptr, physics.data.ptr
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "finger")
            jac_full, rot = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mujoco.mj_jac(model, data, jac_full, rot, data.geom_xpos[gid], int(model.geom_bodyid[gid]))
            jac = jac_full[:2]
            position, velocity = np.asarray(data.geom_xpos[gid][:2]), jac @ v
        task_acc = target_acceleration + kp * (target - position) + kd * (target_velocity - velocity)
        joint_acc = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(2), task_acc)
        state = np.asarray(physics.get_state()).copy()
        nq = len(q)
        b_matrix = nominal.input_matrix(state, action_size)[nq:]
        free = nominal.step(state, np.zeros(action_size))[nq:]
        desired_velocity = v + dt * joint_acc
        action = np.linalg.lstsq(b_matrix, desired_velocity - free, rcond=1e-6)[0]
        return np.clip(action, -1, 1)


class TargetDriver:
    """Moves the target each step; the controller sees the target, never the regime."""

    def __init__(self, env, setup: TaskSetup) -> None:
        self.env, self.setup = env, setup
        self.center = None

    def on_reset(self) -> None:
        if self.setup.domain == "cartpole":
            self.center = np.zeros(2)
        else:
            self.center = np.asarray(self.env.physics.named.model.geom_pos["target"][:2]).copy()

    def update(self, step: int, *physics_list) -> np.ndarray:
        position = target_position(self.setup, step, self.center)
        if self.setup.domain == "cartpole":
            return position
        for physics in (self.env.physics, *physics_list):
            set_target(physics, position)
        return position


# --------------------------------------------------------------------------
# Short-term path: AdEx motor population
# --------------------------------------------------------------------------


@dataclass
class AdExMotorPopulation:
    """Push-pull AdEx neurons per actuator channel.

    Input is the action-space transition error ``e`` (how much extra command
    the world added relative to the intended nominal transition).  The "up"
    neuron is driven by ``-e``, the "down" neuron by ``+e``; their spikes are
    integrated into a decaying motor trace that is added to the command.
    Units are dimensionless; time is in neural substeps.
    """

    n_channels: int
    drive_gain: float = 60.0
    tau_v: float = 2.0
    tau_w: float = 400.0
    subthreshold_a: float = 0.0
    spike_increment: float = 0.15
    delta: float = 0.2
    v_threshold: float = 1.0
    v_peak: float = 2.0
    v_reset: float = 0.0
    substeps: int = 4
    output_gain: float = 0.02
    output_tau_steps: float = 60.0
    output_limit: float = 1.0
    v: np.ndarray = field(init=False)
    w: np.ndarray = field(init=False)
    output: np.ndarray = field(init=False)
    last_spikes: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.v = np.zeros((self.n_channels, 2))
        self.w = np.zeros((self.n_channels, 2))
        self.output = np.zeros(self.n_channels)
        self.last_spikes = np.zeros((self.n_channels, 2))

    def step(self, action_error: np.ndarray) -> np.ndarray:
        error = np.asarray(action_error, dtype=float).reshape(self.n_channels)
        drive = self.drive_gain * np.stack([np.maximum(-error, 0.0), np.maximum(error, 0.0)], axis=1)
        spikes = np.zeros_like(self.v)
        for _ in range(self.substeps):
            exponential = self.delta * np.exp(np.clip((self.v - self.v_threshold) / self.delta, -30.0, 6.0))
            self.v += (-self.v + exponential - self.w + drive) / self.tau_v
            self.w += (self.subthreshold_a * self.v - self.w) / self.tau_w
            fired = self.v >= self.v_peak
            self.v[fired] = self.v_reset
            self.w[fired] += self.spike_increment
            spikes += fired
        self.last_spikes = spikes
        self.output *= np.exp(-1.0 / self.output_tau_steps)
        self.output += self.output_gain * (spikes[:, 0] - spikes[:, 1])
        self.output = np.clip(self.output, -self.output_limit, self.output_limit)
        return self.output.copy()


# --------------------------------------------------------------------------
# Long-term path: world model, habit, value, arbitration
# --------------------------------------------------------------------------


def configuration_features(state, angular: bool) -> np.ndarray:
    """Trig terms of cumulative joint angles for articulated arms (empty otherwise)."""
    if not angular:
        return np.zeros(0)
    q = np.asarray(state)[:len(state) // 2]
    cumulative = np.cumsum(q)
    return np.concatenate([np.sin(cumulative), np.cos(cumulative)])


class NominalModel:
    """Pure f_nom(s, a) queries on a private copy of the nominal physics."""

    def __init__(self, physics) -> None:
        self.physics = physics.copy(share_model=False)
        self.excitation = np.zeros(self.physics.model.ptr.nv)

    def step(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        model, data = self.physics.model.ptr, self.physics.data.ptr
        mujoco.mj_resetData(model, data)
        self.physics.set_state(np.asarray(state))
        self.physics.set_control(np.asarray(action))
        data.qfrc_applied[:] = self.excitation
        mujoco.mj_forward(model, data)
        self.physics.step()
        return np.asarray(self.physics.get_state()).copy()

    def input_matrix(self, state: np.ndarray, action_size: int, epsilon: float = .05) -> np.ndarray:
        columns = []
        for index in range(action_size):
            offset = np.zeros(action_size)
            offset[index] = epsilon
            columns.append((self.step(state, offset) - self.step(state, -offset)) / (2 * epsilon))
        return np.column_stack(columns)


class ResidualWorldModel:
    """MB forward model f_theta = f_nom + W phi(s, a), fitted by RLS."""

    def __init__(self, state_scale, error_scale, action_size: int, forgetting: float = .995, angular: bool = False) -> None:
        self.state_scale = np.asarray(state_scale, dtype=float)
        self.error_scale = np.asarray(error_scale, dtype=float)
        self.state_size = len(self.state_scale)
        self.action_size = action_size
        self.angular = angular
        n_trig = self.state_size if angular else 0  # sin/cos of state_size/2 angles
        # [tanh(s), a, 1, trig(q), a (x) trig(q)]: action columns stay at [state_size, state_size + na)
        self.feature_size = self.state_size + action_size + 1 + n_trig + action_size * n_trig
        self.weights = np.zeros((self.state_size, self.feature_size))
        self.covariance = np.eye(self.feature_size) * 20.0
        self.forgetting = forgetting

    def features(self, state, action) -> np.ndarray:
        action = np.asarray(action)
        trig = configuration_features(state, self.angular)
        return np.concatenate([np.tanh(np.asarray(state) / self.state_scale), action, [1.0], trig, np.outer(action, trig).ravel()])

    def input_jacobian(self, state) -> np.ndarray:
        """d(features)/d(action) is linear: residual B = W @ J (exact for this feature map)."""
        na, trig = self.action_size, configuration_features(state, self.angular)
        jac = np.zeros((self.feature_size, na))
        jac[self.state_size:self.state_size + na] = np.eye(na)
        start = self.state_size + na + 1 + len(trig)
        for index in range(na):
            jac[start + index * len(trig):start + (index + 1) * len(trig), index] = trig
        return jac

    def residual(self, state, action) -> np.ndarray:
        return self.error_scale * (self.weights @ self.features(state, action))

    def update(self, state, action, residual_target) -> None:
        feature = self.features(state, action)
        residual_target = np.asarray(residual_target) / self.error_scale
        cf = self.covariance @ feature
        gain = cf / max(self.forgetting + feature @ cf, 1e-9)
        self.weights += np.outer(residual_target - self.weights @ feature, gain)
        self.covariance = (self.covariance - np.outer(gain, feature) @ self.covariance) / self.forgetting
        self.covariance = np.clip(self.covariance, -1e4, 1e4)
        self.weights = np.clip(self.weights, -1e4, 1e4)

    def inverse_action(self, state, intended_action, nominal_b) -> np.ndarray:
        """Command that realises f_nom(s, a_intended) under the learned model."""
        residual_b = self.error_scale[:, None] * (self.weights @ self.input_jacobian(state))
        drift = self.residual(state, np.zeros(self.action_size))
        try:
            action = np.linalg.lstsq(nominal_b + residual_b, nominal_b @ intended_action - drift, rcond=1e-4)[0]
        except np.linalg.LinAlgError:
            return np.asarray(intended_action)
        if not np.all(np.isfinite(action)):
            return np.asarray(intended_action)
        return np.clip(action, -1, 1)


class HabitPolicy:
    """MF policy: frozen nominal controller + slowly consolidated residual."""

    def __init__(self, state_scale, action_size: int, learning_rate: float, angular: bool = False) -> None:
        self.state_scale = np.asarray(state_scale, dtype=float)
        self.angular = angular
        n_trig = len(self.state_scale) if angular else 0
        self.weights = np.zeros((action_size, action_size + len(self.state_scale) + 1 + n_trig))
        self.learning_rate = learning_rate

    def features(self, state, base_action) -> np.ndarray:
        return np.concatenate([np.asarray(base_action), np.tanh(np.asarray(state) / self.state_scale), [1.0],
                               configuration_features(state, self.angular)])

    def action(self, state, base_action) -> np.ndarray:
        return np.clip(base_action + self.weights @ self.features(state, base_action), -1, 1)

    def consolidate(self, state, base_action, habit_action, executed_action, gate: float = 1.0) -> None:
        """Three-factor habit update: (executed - habit) x features x outcome gate."""
        if self.learning_rate <= 0 or gate <= 0:
            return
        feature = self.features(state, base_action)
        self.weights += gate * self.learning_rate * np.outer(executed_action - habit_action, feature)
        self.weights = np.clip(self.weights, -1.5, 1.5)


class HabitRewardExpectation:
    """MF reward expectation of the habit: RPE = r - rho.

    ``rho`` is the habitual reward rate measured in nominal maintenance
    (after the post-reset settling window).  A stationary but degraded state
    therefore keeps producing negative RPE until the habit is repaired.
    """

    def __init__(self, trial_steps: float = 10.0) -> None:
        self.rho = 1.0
        self.trial_steps = trial_steps
        self.outcome = 1.0

    def fit(self, rewards: np.ndarray) -> np.ndarray:
        """Set rho from nominal rewards; return the nominal trial RPEs."""
        self.rho = float(np.mean(rewards))
        self.outcome = self.rho
        return np.array([self.rpe(r) for r in rewards])

    def rpe(self, reward: float) -> float:
        # A "trial" outcome is the reward averaged over ~trial_steps control steps.
        self.outcome += (float(reward) - self.outcome) / self.trial_steps
        return float(self.outcome - self.rho)


# --------------------------------------------------------------------------
# Ablation conditions
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Condition:
    name: str
    fast: bool
    slow: bool
    sfa: bool = True
    consolidation: bool = True
    memory: bool = False


CONDITIONS = (
    Condition("Frozen", fast=False, slow=False),
    Condition("Fast (AdEx)", fast=True, slow=False),
    Condition("Fast w/o SFA", fast=True, slow=False, sfa=False),
    Condition("Slow (Arbitration)", fast=False, slow=True),
    Condition("Slow w/o consolidation", fast=False, slow=True, consolidation=False),
    Condition("Fast+Slow", fast=True, slow=True),
)
MEMORY_CONDITIONS = (
    Condition("Frozen", fast=False, slow=False),
    Condition("Fast (AdEx)", fast=True, slow=False),
    Condition("Slow (Arbitration)", fast=False, slow=True),
    Condition("Slow+Memory", fast=False, slow=True, memory=True),
    Condition("Slow+Memory w/o consolidation", fast=False, slow=True, consolidation=False, memory=True),
    Condition("Fast+Slow", fast=True, slow=True),
    Condition("Fast+Slow+Memory", fast=True, slow=True, memory=True),
)
CONDITION_BY_NAME = {condition.name: condition for condition in (*CONDITIONS, *MEMORY_CONDITIONS)}


@dataclass(frozen=True)
class StreamConfig:
    episode_steps: int = 1000
    settle_steps: int = 100
    reliability_forgetting: float = 0.995
    arbitration_dt: float = 0.05
    consolidation_rate: float = 1e-3
    failed_outcome_gate: float = 0.0
    spe_tolerance_floor: float = 1.0
    rpe_tolerance_floor: float = 0.05
    pe_percentile: float = 97.5
    memory_evidence_decay: float = 0.8
    memory_novelty: float = 3.0
    memory_novelty_tau: float = 30.0
    memory_grace_steps: int = 300
    memory_switch_margin: float = 5.0
    memory_max_slots: int = 8
    memory_noise_floor: float = 0.1
    memory_noise_tau: float = 200.0
    memory_new_slot_noise: float = 3.0
    memory_slot_forgetting: float = 0.9995


def make_arbitrator(config: StreamConfig, mf_tolerance: float, mb_tolerance: float) -> DynamicBayesianArbitrator:
    # MF reliability (RPE, signed) drives alpha: MF -> MB.
    # MB reliability (SPE, magnitude) drives beta: MB -> MF.
    # alpha(1)=0.01 < beta(1)=0.1: with both systems reliable, habit dominates.
    return DynamicBayesianArbitrator(
        base_reliability=BayesianReliability(tolerance=mf_tolerance, forgetting=config.reliability_forgetting),
        adapted_reliability=BayesianReliability(tolerance=mb_tolerance, forgetting=config.reliability_forgetting),
        maximum_base_to_adapt_rate=1.0,
        maximum_adapt_to_base_rate=1.0,
        base_to_adapt_at_unit_reliability=0.01,
        adapt_to_base_at_unit_reliability=0.10,
        integration_dt=config.arbitration_dt,
    )


def normalized_error(observed, predicted, setup: TaskSetup) -> float:
    residual = (np.asarray(observed) - np.asarray(predicted)) / np.asarray(setup.error_scale)
    return float(np.clip(np.sqrt(np.mean(residual ** 2)), 0, 50))


def flat_observation(timestep, target: np.ndarray | None = None) -> np.ndarray:
    parts = [np.ravel(value) for value in timestep.observation.values()]
    if target is not None:
        parts.append(np.asarray(target))
    return np.concatenate(parts)


# --------------------------------------------------------------------------
# One continual stream
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Segment:
    start: int
    stop: int
    family: str


def active_families(segments: tuple[Segment, ...], step: int) -> frozenset[str]:
    return frozenset(s.family for s in segments if s.start <= step < s.stop)


@dataclass
class ContextSlot:
    """One remembered transition context: model, habit correction, arbitration state."""

    model: ResidualWorldModel
    habit: HabitPolicy
    arbitrator: DynamicBayesianArbitrator
    plastic: bool
    created_step: int
    noise: float = 1.0
    log_evidence: float = 0.0


class ContextMemory:
    """Online latent-context memory for the cognitive path (simplified COIN).

    No regime labels and no pre-trained experts: slot 0 is the frozen nominal
    memory; new slots are created online when no stored model explains the
    observed transitions, and are learned only while they are active.  The
    active slot is inferred from a leaky SPE log-likelihood, so a recurring
    transition is recognised from its dynamics within a few steps and its
    learned model, habit correction and arbitration state are restored.
    """

    def __init__(self, nominal: ContextSlot, factory, config: StreamConfig) -> None:
        self.slots = [nominal]
        self.active = 0
        self.factory = factory
        self.config = config
        self.unexplained = 0.0
        self.last_creation = -10 ** 9

    @property
    def slot(self) -> ContextSlot:
        return self.slots[self.active]

    def observe(self, step, state, command, next_state, nominal_next, setup: TaskSetup) -> bool:
        """Score every slot on the just-observed transition; return True on a switch.

        Must be called before the active slot learns from this transition.
        """
        cfg = self.config
        scaled = []
        for slot in self.slots:
            error = normalized_error(next_state, nominal_next + slot.model.residual(state, command), setup)
            z = min(error / slot.noise, 10.0)
            # Gaussian log-likelihood with a slot-specific noise scale, leaky over time.
            slot.log_evidence = cfg.memory_evidence_decay * slot.log_evidence - 0.5 * z ** 2 - np.log(slot.noise)
            scaled.append(z)
        active = self.slot
        if active.plastic and step - active.created_step >= cfg.memory_grace_steps and scaled[self.active] < cfg.memory_novelty:
            # A learned slot remembers its own typical residual error: RMS over explained
            # samples only, so a context change cannot inflate it (truncation bias ~1%).
            error = scaled[self.active] * active.noise
            variance = active.noise ** 2 + (error ** 2 - active.noise ** 2) / cfg.memory_noise_tau
            active.noise = max(float(np.sqrt(variance)), cfg.memory_noise_floor)
        self.unexplained += (min(scaled) - self.unexplained) / cfg.memory_novelty_tau
        if step - self.last_creation < cfg.memory_grace_steps:
            return False
        if self.unexplained > cfg.memory_novelty and len(self.slots) < cfg.memory_max_slots:
            new = self.factory(self.slot, step)
            new.noise = cfg.memory_new_slot_noise
            new.log_evidence = max(slot.log_evidence for slot in self.slots)
            self.slots.append(new)
            self.active = len(self.slots) - 1
            self.last_creation = step
            self.unexplained = 0.0
            return True
        best = int(np.argmax([slot.log_evidence for slot in self.slots]))
        if best != self.active and self.slots[best].log_evidence - self.slot.log_evidence > cfg.memory_switch_margin:
            self.active = best
            return True
        return False


class Agent:
    """Everything except the environment; owns both adaptation paths."""

    def __init__(self, env, setup: TaskSetup, condition: Condition, config: StreamConfig, root: Path) -> None:
        self.env = env
        self.setup = setup
        self.condition = condition
        self.config = config
        self.action_size = int(np.prod(env.action_spec().shape))
        self.dt = float(env.control_timestep())
        self.base = TrackingController(setup, root)
        self.targets = TargetDriver(env, setup)
        self.nominal = NominalModel(env.physics)
        self.angular = setup.domain == "reacher"
        self.world_model = ResidualWorldModel(setup.state_scale, setup.error_scale, self.action_size, angular=self.angular)
        self.habit = HabitPolicy(
            setup.state_scale, self.action_size,
            config.consolidation_rate if (condition.slow and condition.consolidation) else 0.0,
            angular=self.angular,
        )
        self.fast = AdExMotorPopulation(
            self.action_size,
            spike_increment=0.15 if condition.sfa else 0.0,
        )
        self.value = HabitRewardExpectation()
        self.arbitrator: DynamicBayesianArbitrator | None = None
        self.memory: ContextMemory | None = None
        self.plastic = True

    def _new_slot(self, template: ContextSlot, step: int) -> ContextSlot:
        import copy
        return ContextSlot(
            # Long-lived memories are stiff: they should not be overwritten by the next context.
            model=ResidualWorldModel(self.setup.state_scale, self.setup.error_scale, self.action_size,
                                     forgetting=self.config.memory_slot_forgetting, angular=self.angular),
            habit=HabitPolicy(self.setup.state_scale, self.action_size, self.habit.learning_rate, angular=self.angular),
            arbitrator=copy.deepcopy(template.arbitrator),
            plastic=True,
            created_step=step,
        )

    def init_memory(self) -> None:
        nominal = ContextSlot(self.world_model, self.habit, self.arbitrator, plastic=False, created_step=0,
                              noise=max(self.nominal_spe, self.config.memory_noise_floor))
        self.memory = ContextMemory(nominal, self._new_slot, self.config)
        self.load_slot()

    def load_slot(self) -> None:
        slot = self.memory.slot
        self.world_model, self.habit, self.arbitrator, self.plastic = slot.model, slot.habit, slot.arbitrator, slot.plastic

    def base_action(self, episode_step: int) -> np.ndarray:
        return self.base.action(self.env.physics, episode_step, self.targets.center, self.nominal, self.action_size, self.dt)

    # ---- calibration (identical for every condition) --------------------
    def calibrate(self) -> None:
        """One clean nominal habit episode: reward rate, PE tolerances, burn-in."""
        cfg, setup = self.config, self.setup
        world = World(self.env, setup)
        self.env.reset()
        self.targets.on_reset()
        rewards, spes = [], []
        for step in range(cfg.episode_steps):
            excitation = excitation_force(setup, step, self.env.physics.model.ptr.nv)
            world.apply_forces(excitation)
            self.nominal.excitation = excitation
            target = self.targets.update(step, self.nominal.physics)
            state = np.asarray(self.env.physics.get_state()).copy()
            action = self.base_action(step)
            predicted = self.nominal.step(state, action)
            self.env.step(action)
            rewards.append(tracking_reward(self.env.physics, setup, target))
            spes.append(normalized_error(self.env.physics.get_state(), predicted, setup))
        settled = slice(cfg.settle_steps, None)
        rewards, spes = np.array(rewards)[settled], np.array(spes)[settled]
        rpes = self.value.fit(rewards)
        self.mf_tolerance = max(float(np.percentile(np.abs(rpes), cfg.pe_percentile)), cfg.rpe_tolerance_floor)
        self.nominal_spe = float(np.percentile(spes, cfg.pe_percentile))
        self.mb_tolerance = max(self.nominal_spe, cfg.spe_tolerance_floor)
        self.arbitrator = make_arbitrator(cfg, self.mf_tolerance, self.mb_tolerance)
        for rpe, spe in zip(rpes, spes):
            self.arbitrator.base_reliability.update(rpe)
            self.arbitrator.adapted_reliability.update(spe)
        equilibrium, _ = self.arbitrator.equilibrium_and_time_constant()
        self.arbitrator.adapted_probability = equilibrium


def run_stream(
    root: Path,
    setup: TaskSetup,
    condition: Condition,
    segments: tuple[Segment, ...],
    total_steps: int,
    seed: int,
    config: StreamConfig = StreamConfig(),
    record: bool = False,
) -> dict:
    env = suite.load(setup.domain, setup.task, task_kwargs={"random": seed})
    agent = Agent(env, setup, condition, config, root)
    agent.calibrate()
    if condition.memory:
        agent.init_memory()
    world = World(env, setup)
    nv = env.physics.model.ptr.nv
    rewards = np.zeros(total_steps)
    spikes = np.zeros(total_steps)
    p_trace = np.zeros(total_steps)
    slot_trace = np.zeros(total_steps, dtype=int)
    rows = []
    adaptive = condition.fast or condition.slow
    timestep = None
    for step in range(total_steps):
        if step % config.episode_steps == 0:
            timestep = env.reset()
            agent.targets.on_reset()
        episode_step = step % config.episode_steps
        target = agent.targets.update(episode_step, agent.nominal.physics)
        world.set_active(active_families(segments, step))
        excitation = excitation_force(setup, step, nv)
        world.apply_forces(excitation)
        agent.nominal.excitation = excitation

        state = np.asarray(env.physics.get_state()).copy()
        base_action = agent.base_action(episode_step)
        habit_action = agent.habit.action(state, base_action) if condition.slow else base_action
        p_mb = agent.arbitrator.adapted_probability if condition.slow else 0.0
        command = habit_action
        if adaptive:
            nominal_b = agent.nominal.input_matrix(state, agent.action_size)
            if condition.slow:
                mb_action = agent.world_model.inverse_action(state, base_action, nominal_b)
                command = (1 - p_mb) * habit_action + p_mb * mb_action
            if condition.fast:
                command = command + agent.fast.output
            command = np.clip(command, -1, 1)
            nominal_next = agent.nominal.step(state, command)
            mb_prediction = nominal_next + agent.world_model.residual(state, command)
            intended_next = agent.nominal.step(state, base_action)

        timestep = env.step(command)
        next_state = np.asarray(env.physics.get_state()).copy()
        reward = tracking_reward(env.physics, setup, target)
        rewards[step] = reward
        spe = rpe = action_error_norm = np.nan
        if adaptive:
            weights = 1.0 / np.asarray(setup.error_scale)
            deviation = (next_state - intended_next) * weights
            # s' - f_nom(s, a0) ~= B[(a - a0) + d]  ->  e = (a - a0) + d, where d is
            # the disturbance-equivalent command.  e -> 0 when the world realises
            # the nominal intention.
            action_error = np.linalg.lstsq(nominal_b * weights[:, None], deviation, rcond=1e-4)[0]
            action_error_norm = float(np.linalg.norm(action_error))
            if condition.fast:
                agent.fast.step(action_error)
                spikes[step] = float(agent.fast.last_spikes.sum())
            if condition.slow:
                spe = normalized_error(next_state, mb_prediction, setup)
                rpe = agent.value.rpe(reward)
                if episode_step >= config.settle_steps:
                    agent.arbitrator.update(rpe, spe)
                else:  # acquisition after reset: MF evidence is not attributable
                    agent.arbitrator.adapted_reliability.update(spe)
                switched = False
                if agent.memory is not None and episode_step >= config.settle_steps:
                    # Post-reset acquisition transitions are out-of-distribution for every
                    # memory; like MF evidence, they do not update context beliefs.
                    switched = agent.memory.observe(step, state, command, next_state, nominal_next, setup)
                if agent.plastic:  # the frozen nominal memory never learns
                    agent.world_model.update(state, command, next_state - nominal_next)
                    # Stamp in only commands whose outcome met the habitual expectation.
                    gate = 1.0 if rpe > -agent.mf_tolerance else config.failed_outcome_gate
                    agent.habit.consolidate(state, base_action, habit_action, command, gate)
                if switched:  # takes effect from the next action
                    agent.load_slot()
        p_trace[step] = p_mb
        slot_trace[step] = agent.memory.active if agent.memory is not None else 0

        if record:
            rows.append({
                "step": step, "reward": reward, "active": "+".join(sorted(world.active)) or "nominal",
                "p_mb": p_mb, "fast_output": float(np.linalg.norm(agent.fast.output)) if condition.fast else 0.0,
                "spikes": spikes[step], "habit_norm": float(np.linalg.norm(agent.habit.weights)),
                "habit_correction": float(np.linalg.norm(habit_action - base_action)),
                "slot": slot_trace[step],
                "spe": spe, "rpe": rpe, "action_error": action_error_norm,
                "chi_mf": agent.arbitrator.base_reliability.zero_error_reliability() if condition.slow else np.nan,
                "chi_mb": agent.arbitrator.adapted_reliability.zero_error_reliability() if condition.slow else np.nan,
            })
    result = {"rewards": rewards, "spikes": spikes, "p_mb": p_trace, "slot": slot_trace,
              "slot_count": len(agent.memory.slots) if agent.memory is not None else 1}
    if record:
        result["trajectory"] = pd.DataFrame(rows)
    return result


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ExperimentConfig:
    seeds: tuple[int, ...] = (14100, 14101, 14102, 14103)
    durations: tuple[int, ...] = (30, 100, 300, 1000, 3000, 8000)
    onset: int = 300
    post_steps: int = 400
    early_steps: int = 50
    exposure_steps: int = 4000
    washout_steps: int = 2000
    reexposure_steps: int = 1000
    probe_steps: int = 200


def _sweep_job(args) -> dict:
    root, task, family, duration, condition, seed, cfg = args
    onset = cfg.onset
    result = run_stream(
        Path(root), TASK_BY_KEY[task], CONDITION_BY_NAME[condition],
        (Segment(onset, onset + duration, family),), onset + duration + cfg.post_steps, seed,
    )
    rewards, spikes, p_mb = result["rewards"], result["spikes"], result["p_mb"]
    during = slice(onset, onset + duration)
    row = {
        "task": task, "family": family, "duration": duration, "condition": condition, "seed": seed,
        "reward_before": float(rewards[:onset].mean()),
        "reward_during": float(rewards[during].mean()),
        "reward_early": float(rewards[onset:onset + min(duration, cfg.early_steps)].mean()),
        "reward_post": float(rewards[onset + duration:].mean()),
        "spikes_during": float(spikes[during].mean()),
        "p_mb_during": float(p_mb[during].mean()),
    }
    if duration == max(cfg.durations):
        row["trace_reward"] = rewards[during].astype(np.float32)
        row["trace_spikes"] = spikes[during].astype(np.float32)
        row["trace_p_mb"] = p_mb[during].astype(np.float32)
    return row


def _reexposure_segments(family: str, cfg: ExperimentConfig) -> tuple[tuple[Segment, ...], int, int, int]:
    first = cfg.onset
    offset = first + cfg.exposure_steps
    second = offset + cfg.washout_steps
    segments = (Segment(first, offset, family), Segment(second, second + cfg.reexposure_steps, family))
    return segments, first, offset, second


def _reexposure_job(args) -> dict:
    root, task, family, condition, seed, cfg, record = args
    segments, first, offset, second = _reexposure_segments(family, cfg)
    total = second + cfg.reexposure_steps + cfg.post_steps
    result = run_stream(Path(root), TASK_BY_KEY[task], CONDITION_BY_NAME[condition], segments, total, seed, record=record)
    rewards, spikes = result["rewards"], result["spikes"]
    k = cfg.probe_steps
    row = {
        "task": task, "family": family, "condition": condition, "seed": seed,
        "first_exposure": float(rewards[first:first + k].mean()),
        "late_exposure": float(rewards[offset - 1000:offset].mean()),
        "aftereffect": float(rewards[offset:offset + k].mean()),
        "second_exposure": float(rewards[second:second + k].mean()),
        "spikes_first": float(spikes[first:first + k].mean()),
        "spikes_late": float(spikes[offset - 1000:offset].mean()),
        "spikes_second": float(spikes[second:second + k].mean()),
    }
    if record:
        frame = result["trajectory"]
        frame.insert(0, "condition", condition)
        frame.insert(0, "family", family)
        frame.insert(0, "task", task)
        row["trajectory"] = frame
    return row


def run_experiment(root: Path, cfg: ExperimentConfig = ExperimentConfig(), processes: int = 10) -> Path:
    from .two_timescale_report import write_report

    output = root / "results_two_timescale"
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    conditions = [c.name for c in CONDITIONS]
    sweep_jobs = [
        (str(root), t.key, f, d, c, seed, cfg)
        for t in TASKS for f in FAMILIES for d in cfg.durations for c in conditions for seed in cfg.seeds
    ]
    trace_conditions = ("Frozen", "Fast (AdEx)", "Slow (Arbitration)", "Fast+Slow")
    reexposure_jobs = [
        (str(root), t.key, f, c, seed, cfg, seed == cfg.seeds[0] and c in trace_conditions)
        for t in TASKS for f in FAMILIES for c in conditions for seed in cfg.seeds
    ]
    # Longest jobs first keeps the pool busy.
    sweep_jobs.sort(key=lambda job: -job[3])
    with Pool(processes) as pool:
        sweep_rows = pool.map(_sweep_job, sweep_jobs, chunksize=1)
        reexposure_rows = pool.map(_reexposure_job, reexposure_jobs, chunksize=1)

    traces = {}
    for row in sweep_rows:
        if "trace_reward" in row:
            key = f"{row['task']}|{row['family']}|{row['condition']}|{row['seed']}"
            traces[key + "|reward"] = row.pop("trace_reward")
            traces[key + "|spikes"] = row.pop("trace_spikes")
            traces[key + "|p_mb"] = row.pop("trace_p_mb")
    np.savez_compressed(output / "long_exposure_traces.npz", **traces)
    sweep = pd.DataFrame(sweep_rows)
    sweep.to_csv(output / "duration_sweep.csv", index=False)

    trajectories = [row.pop("trajectory") for row in reexposure_rows if "trajectory" in row]
    reexposure = pd.DataFrame(reexposure_rows)
    reexposure.to_csv(output / "reexposure.csv", index=False)
    pd.concat(trajectories, ignore_index=True).to_csv(output / "representative_trajectories.csv.gz", index=False)

    (output / "experiment.json").write_text(json.dumps({
        "experiment": asdict(cfg),
        "stream": asdict(StreamConfig()),
        "tasks": [asdict(t) for t in TASKS],
        "families": FAMILIES,
        "conditions": [asdict(c) for c in CONDITIONS],
        "wall_time_s": time.perf_counter() - started,
    }, indent=2), encoding="utf-8")
    write_report(output, cfg)
    return output


# --------------------------------------------------------------------------
# Recurrence experiment: does the cognitive path remember transitions?
# --------------------------------------------------------------------------

NOVEL_PARTNER = {"wind": "friction", "friction": "mass", "mass": "gain", "gain": "wind"}
PROTOCOLS = ("A-wash-A", "A-wash-B", "A-B-A")


@dataclass(frozen=True)
class RecurrenceConfig:
    seeds: tuple[int, ...] = (14100, 14101, 14102, 14103)
    onset: int = 300
    exposure_steps: int = 3000
    washout_steps: int = 2000
    probe_steps: int = 1000
    post_steps: int = 400
    windows: tuple[tuple[int, int], ...] = ((0, 50), (50, 200), (200, 1000))


def recurrence_segments(protocol: str, family: str, cfg: RecurrenceConfig) -> tuple[tuple[Segment, ...], int, int]:
    """Second-phase onsets sit at the same episode step as the first onset."""
    first, offset = cfg.onset, cfg.onset + cfg.exposure_steps
    partner = NOVEL_PARTNER[family]
    if protocol == "A-wash-A":
        second = offset + cfg.washout_steps
        return (Segment(first, offset, family), Segment(second, second + cfg.probe_steps, family)), first, second
    if protocol == "A-wash-B":
        second = offset + cfg.washout_steps
        return (Segment(first, offset, family), Segment(second, second + cfg.probe_steps, partner)), first, second
    if protocol == "A-B-A":
        second = offset + cfg.exposure_steps
        return (Segment(first, offset, family), Segment(offset, second, partner),
                Segment(second, second + cfg.probe_steps, family)), first, second
    raise ValueError(protocol)


_REFERENCE_CACHE: dict[tuple, np.ndarray] = {}


def nominal_reference(root: str, task: str, seed: int, total: int) -> np.ndarray:
    """Frozen controller with no perturbation: the reward each window *could* have had."""
    key = (task, seed, total)
    if key not in _REFERENCE_CACHE:
        _REFERENCE_CACHE[key] = run_stream(Path(root), TASK_BY_KEY[task], CONDITION_BY_NAME["Frozen"], (), total, seed)["rewards"]
    return _REFERENCE_CACHE[key]


def _recurrence_job(args) -> dict:
    root, task, family, protocol, condition, seed, cfg, record = args
    segments, first, second = recurrence_segments(protocol, family, cfg)
    total = second + cfg.probe_steps + cfg.post_steps
    result = run_stream(Path(root), TASK_BY_KEY[task], CONDITION_BY_NAME[condition], segments, total, seed, record=record)
    rewards, slots = result["rewards"], result["slot"]
    reference = nominal_reference(root, task, seed, total)
    offset = first + cfg.exposure_steps
    row = {"task": task, "family": family, "partner": NOVEL_PARTNER[family], "protocol": protocol,
           "condition": condition, "seed": seed, "slot_count": result["slot_count"]}
    for start, stop in cfg.windows:
        for phase, onset in (("first", first), ("second", second)):
            window = slice(onset + start, onset + stop)
            row[f"{phase}_{start}_{stop}"] = float(rewards[window].mean())
            # Loss = reward the unperturbed episode had in the same window minus achieved.
            row[f"loss_{phase}_{start}_{stop}"] = float(reference[window].mean() - rewards[window].mean())
    row["washout_0_200"] = float(rewards[offset:offset + 200].mean()) if protocol != "A-B-A" else np.nan
    a_slot = int(slots[offset - 1])
    row["a_slot_is_learned"] = bool(a_slot != 0)
    probe = slots[second:second + 300]
    hits = np.flatnonzero(probe == a_slot)
    row["recall_latency"] = float(hits[0]) if len(hits) and a_slot != 0 else np.nan
    row["recalled_a"] = bool(a_slot != 0 and slots[second + 150] == a_slot)
    if protocol != "A-wash-A":
        b_window = slots[offset + 300:offset + cfg.exposure_steps] if protocol == "A-B-A" else slots[second + 150:second + cfg.probe_steps]
        row["b_separated"] = bool(a_slot != 0 and np.mean(b_window == a_slot) < 0.5)
    if record:
        frame = result["trajectory"]
        for name, value in (("protocol", protocol), ("condition", condition), ("family", family), ("task", task)):
            frame.insert(0, name, value)
        row["trajectory"] = frame
    return row


def run_recurrence_experiment(root: Path, cfg: RecurrenceConfig = RecurrenceConfig(), processes: int = 10) -> Path:
    from .two_timescale_report import write_recurrence_report

    output = root / "results_two_timescale" / "recurrence"
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    trace_conditions = ("Fast (AdEx)", "Slow (Arbitration)", "Slow+Memory", "Fast+Slow+Memory", "Frozen")
    jobs = [
        (str(root), t.key, f, protocol, c.name, seed, cfg,
         seed == cfg.seeds[0] and protocol == "A-B-A" and c.name in trace_conditions)
        for t in TASKS for f in FAMILIES for protocol in PROTOCOLS for c in MEMORY_CONDITIONS for seed in cfg.seeds
    ]
    with Pool(processes) as pool:
        rows = pool.map(_recurrence_job, jobs, chunksize=1)
    trajectories = [row.pop("trajectory") for row in rows if "trajectory" in row]
    pd.DataFrame(rows).to_csv(output / "recurrence.csv", index=False)
    pd.concat(trajectories, ignore_index=True).to_csv(output / "aba_trajectories.csv.gz", index=False)
    (output / "experiment.json").write_text(json.dumps({
        "recurrence": asdict(cfg), "stream": asdict(StreamConfig()),
        "conditions": [asdict(c) for c in MEMORY_CONDITIONS], "novel_partner": NOVEL_PARTNER,
        "wall_time_s": time.perf_counter() - started,
    }, indent=2), encoding="utf-8")
    write_recurrence_report(output, cfg)
    return output
