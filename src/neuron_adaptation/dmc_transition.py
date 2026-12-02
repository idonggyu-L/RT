"""DeepMind Control Suite CartPole with abrupt transition-kernel shifts.

The benchmark uses the official DMC CartPole XML, MuJoCo RK4 integration and
the dense ``cartpole/balance`` reward.  CEM policies are trained from DMC
rollout returns.  At evaluation time a causal HMM (optionally AdEx-gated)
selects among regime-specific learned policies after unannounced model swaps.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path

# Physics-only runs must not initialize a windowing backend.  A rendering
# process can explicitly set MUJOCO_GL=glfw before importing this module.
os.environ.setdefault("MUJOCO_GL", "disable")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd
from dm_control.suite import cartpole
from dm_control.utils import rewards
from lxml import etree
from scipy.special import logsumexp


@dataclass(frozen=True)
class DMCRegime:
    name: str
    cart_mass: float
    pole_mass: float
    pole_length: float
    actuator_gear: float
    # CartPole's contacts are disabled in the official DMC XML, so floor/geom
    # friction does not affect the transition kernel.  Rail friction is instead
    # represented by the slider joint's Coulomb loss and viscous damping.
    slider_frictionloss_n: float = 0.0
    slider_damping_ns_m: float = 5e-4
    hinge_damping_nms_rad: float = 2e-6


@dataclass(frozen=True)
class DMCConfig:
    horizon_steps: int = 1000
    switch_steps: tuple[int, ...] = (200, 400, 600, 800)
    external_force_std_n: float = 0.35
    switch_force_n: float = 6.0
    hmm_stay_probability: float = 0.9975
    transition_noise_scale: tuple[float, ...] = (3e-5, 0.005, 3e-5, 0.008)
    posterior_detection_threshold: float = 0.80
    posterior_detection_hold_steps: int = 3
    # Selected on gate-validation seeds 8500--8507. Final evaluation begins
    # at 9100 and is never used for gate selection.
    adex_tau_v_steps: float = 2.0
    adex_tau_w_steps: float = 60.0
    adex_drive: float = 1.0
    adex_threshold: float = 1.0
    adex_delta: float = 0.25
    adex_reset: float = 0.0
    adex_spike_increment: float = 2.0
    adex_event_stay_probability: float = 0.80
    adex_event_duration_steps: int = 4
    failure_angle_deg: float = 12.0
    failure_position_m: float = 1.75
    evaluation_window_steps: int = 125


@dataclass(frozen=True)
class DMCExperimentConfig:
    episodes: int = 64
    training_seed: int = 7100
    validation_seed: int = 8100
    evaluation_seed: int = 9100
    training_horizon_steps: int = 400
    cem_iterations: int = 20
    cem_population: int = 48
    cem_elite_fraction: float = 0.15
    cem_rollouts_per_candidate: int = 4


DMC_REGIMES = (
    DMCRegime("nominal", 1.0, 0.10, 1.0, 10.0),
    DMCRegime("long_heavy", 1.8, 0.22, 1.8, 6.5),
    DMCRegime("short_light", 0.60, 0.06, 0.50, 10.0),
    DMCRegime(
        "high_rail_friction",
        1.0,
        0.10,
        1.0,
        10.0,
        slider_frictionloss_n=2.0,
        slider_damping_ns_m=0.08,
    ),
    DMCRegime("reversed_actuator", 1.0, 0.10, 1.0, -8.0),
)

DMC_MODELS = (
    "DMC Frozen RL",
    "DMC Domain-randomized RL",
    "DMC All-regime robust RL",
    "DMC Adaptive HMM-RL",
    "DMC AdEx-HMM-RL",
    "DMC Oracle RL",
)
DMC_ADAPTIVE_MODELS = ("DMC Adaptive HMM-RL", "DMC AdEx-HMM-RL")
DMC_SCENARIOS = ("transition_only", "impulse_only", "transition_and_impulse")


def dmc_model_xml(regime: DMCRegime) -> tuple[str, dict[str, bytes]]:
    """Return the official DMC CartPole XML with one regime substituted."""
    xml, assets = cartpole.get_model_and_assets()
    root = etree.fromstring(xml)
    root.find('.//geom[@name="cart"]').set("mass", str(regime.cart_mass))
    pole = root.find('.//geom[@name="pole_1"]')
    pole.set("mass", str(regime.pole_mass))
    pole.set("fromto", f"0 0 0 0 0 {regime.pole_length}")
    slider = root.find('.//joint[@name="slider"]')
    slider.set("frictionloss", str(regime.slider_frictionloss_n))
    slider.set("damping", str(regime.slider_damping_ns_m))
    root.find('.//joint[@name="hinge_1"]').set(
        "damping", str(regime.hinge_damping_nms_rad)
    )
    root.find('.//motor[@name="slide"]').set("gear", str(regime.actuator_gear))
    return etree.tostring(root).decode(), assets


def build_dmc_model(regime: DMCRegime) -> mujoco.MjModel:
    xml, assets = dmc_model_xml(regime)
    return mujoco.MjModel.from_xml_string(xml, assets)


def state_from_data(data: mujoco.MjData) -> np.ndarray:
    return np.array([data.qpos[0], data.qvel[0], data.qpos[1], data.qvel[1]])


def set_data_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    state: np.ndarray,
    time_s: float = 0.0,
) -> None:
    data.qpos[:] = [state[0], state[2]]
    data.qvel[:] = [state[1], state[3]]
    data.time = time_s
    data.ctrl[:] = 0.0
    data.qfrc_applied[:] = 0.0
    mujoco.mj_forward(model, data)


def dmc_step(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    action: float,
    external_force_n: float = 0.0,
) -> np.ndarray:
    data.ctrl[0] = float(np.clip(action, -1.0, 1.0))
    data.qfrc_applied[:] = 0.0
    data.qfrc_applied[0] = external_force_n
    mujoco.mj_step(model, data)
    data.qfrc_applied[:] = 0.0
    return state_from_data(data)


def dmc_balance_reward(state: np.ndarray, action: float) -> float:
    """Exact dense reward factors used by DMC cartpole.Balance."""
    x, _, theta, theta_dot = state
    upright = (np.cos(theta) + 1.0) / 2.0
    centered = (1.0 + rewards.tolerance(x, margin=2.0)) / 2.0
    small_control = rewards.tolerance(
        action,
        margin=1.0,
        value_at_margin=0.0,
        sigmoid="quadratic",
    )
    small_control = (4.0 + small_control) / 5.0
    small_velocity = (1.0 + rewards.tolerance(theta_dot, margin=5.0)) / 2.0
    return float(upright * centered * small_control * small_velocity)


def initial_dmc_state(seed: int) -> np.ndarray:
    """Reproduce DMC Balance.initialize_episode for a one-pole model."""
    rng = np.random.RandomState(seed)
    x = rng.uniform(-0.1, 0.1)
    theta = rng.uniform(-0.034, 0.034)
    x_dot, theta_dot = 0.01 * rng.randn(2)
    return np.array([x, x_dot, theta, theta_dot], dtype=float)


def dmc_policy_action(weights: np.ndarray, state: np.ndarray) -> float:
    return float(np.clip(-np.dot(weights, state), -1.0, 1.0))


class DMCModelBank:
    """Compiled MuJoCo models and reusable one-step prediction buffers."""

    def __init__(self, regimes: tuple[DMCRegime, ...] = DMC_REGIMES) -> None:
        self.regimes = regimes
        self.models = tuple(build_dmc_model(regime) for regime in regimes)
        self.prediction_data = tuple(mujoco.MjData(model) for model in self.models)

    def predict(self, index: int, state: np.ndarray, action: float) -> np.ndarray:
        model = self.models[index]
        data = self.prediction_data[index]
        set_data_state(model, data, state)
        return dmc_step(model, data, action)


class DMCRegimeFilter:
    def __init__(
        self,
        bank: DMCModelBank,
        config: DMCConfig,
        initial_posterior: np.ndarray | None = None,
    ) -> None:
        self.bank = bank
        self.config = config
        count = len(bank.regimes)
        if initial_posterior is None:
            self.posterior = np.full(count, 1.0 / count)
        else:
            self.posterior = np.asarray(initial_posterior, dtype=float).copy()
            self.posterior /= self.posterior.sum()
        self.last_surprise = 0.0
        self.last_event = False
        self.last_stay_probability = config.hmm_stay_probability

    def _scores(
        self, state: np.ndarray, action: float, next_state: np.ndarray
    ) -> np.ndarray:
        scale = np.asarray(self.config.transition_noise_scale)
        scores = []
        for index in range(len(self.bank.regimes)):
            residual = (next_state - self.bank.predict(index, state, action)) / scale
            scores.append(float(np.mean(residual**2)))
        return np.asarray(scores)

    def _posterior(self, scores: np.ndarray, stay: float) -> np.ndarray:
        count = len(scores)
        transition = np.full((count, count), (1.0 - stay) / (count - 1))
        np.fill_diagonal(transition, stay)
        prior = self.posterior @ transition
        log_posterior = np.log(np.maximum(prior, 1e-300)) - 0.5 * 4 * scores
        return np.exp(log_posterior - logsumexp(log_posterior))

    def update(
        self, state: np.ndarray, action: float, next_state: np.ndarray
    ) -> np.ndarray:
        scores = self._scores(state, action, next_state)
        incumbent = int(np.argmax(self.posterior))
        self.last_surprise = float(np.sqrt(scores[incumbent]))
        self.last_event = False
        self.last_stay_probability = self.config.hmm_stay_probability
        self.posterior = self._posterior(scores, self.config.hmm_stay_probability)
        return self.posterior.copy()


class DMCAdExRegimeFilter(DMCRegimeFilter):
    def __init__(
        self,
        bank: DMCModelBank,
        config: DMCConfig,
        initial_posterior: np.ndarray | None = None,
    ) -> None:
        super().__init__(bank, config, initial_posterior)
        self.v = 0.0
        self.w = 0.0
        self.event_steps_remaining = 0

    def _advance(self, drive: float) -> float:
        config = self.config
        exponential = config.adex_delta * np.exp(
            np.clip(
                (self.v - config.adex_threshold) / config.adex_delta,
                -20.0,
                4.0,
            )
        )
        self.v += (
            -self.v + config.adex_drive * drive - self.w + exponential
        ) / config.adex_tau_v_steps
        self.w += -self.w / config.adex_tau_w_steps
        event = self.v >= config.adex_threshold
        if event:
            self.v = config.adex_reset
            self.w += config.adex_spike_increment
            self.event_steps_remaining = config.adex_event_duration_steps
        if self.event_steps_remaining > 0:
            stay = config.adex_event_stay_probability
            self.event_steps_remaining -= 1
        else:
            stay = config.hmm_stay_probability
        self.last_event = bool(event)
        self.last_stay_probability = stay
        return stay

    def update(
        self, state: np.ndarray, action: float, next_state: np.ndarray
    ) -> np.ndarray:
        scores = self._scores(state, action, next_state)
        incumbent = int(np.argmax(self.posterior))
        raw_surprise = float(np.sqrt(scores[incumbent]))
        standard = self._posterior(scores, self.config.hmm_stay_probability)
        unresolved = (
            raw_surprise * float(standard[incumbent])
            if int(np.argmax(standard)) == incumbent
            else 0.0
        )
        stay = self._advance(unresolved)
        self.posterior = self._posterior(scores, stay) if stay < self.config.hmm_stay_probability else standard
        self.last_surprise = raw_surprise
        return self.posterior.copy()


def _training_pool(
    kind: str,
    rng: np.random.Generator,
    count: int,
    regimes: tuple[DMCRegime, ...],
) -> list[DMCRegime]:
    if kind.startswith("expert_"):
        return [regimes[int(kind.split("_")[1])]] * count
    if kind == "domain_randomized":
        return [
            DMCRegime(
                "randomized",
                float(rng.uniform(0.55, 1.95)),
                float(rng.uniform(0.05, 0.24)),
                float(rng.uniform(0.45, 1.85)),
                float(rng.uniform(6.0, 11.0)),
                slider_frictionloss_n=float(rng.uniform(0.0, 1.0)),
                slider_damping_ns_m=float(np.exp(rng.uniform(np.log(5e-4), np.log(0.04)))),
            )
            for _ in range(count)
        ]
    if kind == "all_regime":
        return [regimes[int(index)] for index in rng.integers(0, len(regimes), count)]
    raise ValueError(kind)


def _dmc_rollout_return(
    weights: np.ndarray,
    model: mujoco.MjModel,
    initial_state: np.ndarray,
    force_noise: np.ndarray,
) -> float:
    data = mujoco.MjData(model)
    set_data_state(model, data, initial_state)
    total = 0.0
    for force in force_noise:
        state = state_from_data(data)
        action = dmc_policy_action(weights, state)
        next_state = dmc_step(model, data, action, float(force))
        total += dmc_balance_reward(next_state, action)
    return total


def train_dmc_policy(
    kind: str,
    config: DMCConfig,
    experiment: DMCExperimentConfig,
    regimes: tuple[DMCRegime, ...] = DMC_REGIMES,
) -> tuple[np.ndarray, pd.DataFrame]:
    """CEM policy search using only MuJoCo/DMC rollout returns."""
    offset = sum((index + 1) * ord(char) for index, char in enumerate(kind))
    rng = np.random.default_rng(experiment.training_seed + offset)
    mean = np.zeros(4)
    std = np.array([3.0, 4.0, 22.0, 8.0])
    elite_count = max(4, int(experiment.cem_population * experiment.cem_elite_fraction))
    history = []
    best_weights = mean.copy()
    best_score = -np.inf
    for iteration in range(experiment.cem_iterations):
        population = rng.normal(mean, std, (experiment.cem_population, 4))
        pool = _training_pool(
            kind, rng, experiment.cem_rollouts_per_candidate, regimes
        )
        models = [build_dmc_model(regime) for regime in pool]
        initial_states = [
            initial_dmc_state(experiment.training_seed + 100 * iteration + index)
            for index in range(len(pool))
        ]
        force_noise = rng.normal(
            0.0,
            config.external_force_std_n,
            (len(pool), experiment.training_horizon_steps),
        )
        scores = np.empty(len(population))
        for candidate_index, weights in enumerate(population):
            scores[candidate_index] = np.mean(
                [
                    _dmc_rollout_return(
                        weights, model, initial_state, noise
                    )
                    for model, initial_state, noise in zip(
                        models, initial_states, force_noise
                    )
                ]
            )
        elite_indices = np.argsort(scores)[-elite_count:]
        elites = population[elite_indices]
        mean = 0.25 * mean + 0.75 * elites.mean(axis=0)
        std = 0.25 * std + 0.75 * (
            elites.std(axis=0) + np.array([0.02, 0.02, 0.08, 0.03])
        )
        best_index = int(np.argmax(scores))
        if scores[best_index] > best_score:
            best_score = float(scores[best_index])
            best_weights = population[best_index].copy()
        history.append(
            {
                "policy": kind,
                "iteration": iteration,
                "population_mean_return": float(scores.mean()),
                "elite_mean_return": float(scores[elite_indices].mean()),
                "best_return": float(scores.max()),
            }
        )
    # Select mean versus best on disjoint validation rollouts.
    final_pool = [mean, best_weights]
    validation_regimes = _training_pool(kind, rng, 12, regimes)
    validation_models = [build_dmc_model(regime) for regime in validation_regimes]
    validation_scores = []
    for candidate in final_pool:
        validation_scores.append(
            np.mean(
                [
                    _dmc_rollout_return(
                        candidate,
                        model,
                        initial_dmc_state(experiment.validation_seed + index),
                        rng.normal(
                            0.0,
                            config.external_force_std_n,
                            experiment.training_horizon_steps,
                        ),
                    )
                    for index, model in enumerate(validation_models)
                ]
            )
        )
    return final_pool[int(np.argmax(validation_scores))], pd.DataFrame(history)


def train_dmc_policy_bank(
    config: DMCConfig,
    experiment: DMCExperimentConfig,
    regimes: tuple[DMCRegime, ...] = DMC_REGIMES,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    policies = {}
    histories = []
    for index in range(len(regimes)):
        key = f"expert_{index}"
        policies[key], history = train_dmc_policy(key, config, experiment, regimes)
        histories.append(history)
    for key in ("domain_randomized", "all_regime"):
        policies[key], history = train_dmc_policy(key, config, experiment, regimes)
        histories.append(history)
    return policies, pd.concat(histories, ignore_index=True)


def dmc_regime_schedule(scenario: str, config: DMCConfig) -> np.ndarray:
    schedule = np.zeros(config.horizon_steps, dtype=int)
    if scenario != "impulse_only":
        for index, switch in enumerate(config.switch_steps, start=1):
            schedule[switch:] = index
    return schedule


def _controller_action(
    model: str,
    state: np.ndarray,
    posterior: np.ndarray,
    true_regime: int,
    policies: dict[str, np.ndarray],
) -> float:
    if model == "DMC Frozen RL":
        return dmc_policy_action(policies["expert_0"], state)
    if model == "DMC Domain-randomized RL":
        return dmc_policy_action(policies["domain_randomized"], state)
    if model == "DMC All-regime robust RL":
        return dmc_policy_action(policies["all_regime"], state)
    expert_actions = np.array(
        [
            dmc_policy_action(policies[f"expert_{index}"], state)
            for index in range(len(posterior))
        ]
    )
    if model in DMC_ADAPTIVE_MODELS:
        return float(np.dot(posterior, expert_actions))
    if model == "DMC Oracle RL":
        return float(expert_actions[true_regime])
    raise ValueError(model)


def simulate_dmc_episode(
    controller: str,
    scenario: str,
    episode_seed: int,
    policies: dict[str, np.ndarray],
    config: DMCConfig,
    regimes: tuple[DMCRegime, ...] = DMC_REGIMES,
    bank: DMCModelBank | None = None,
) -> pd.DataFrame:
    bank = bank or DMCModelBank(regimes)
    rng = np.random.default_rng(episode_seed + 50000)
    schedule = dmc_regime_schedule(scenario, config)
    initial_posterior = np.zeros(len(regimes))
    initial_posterior[0] = 1.0
    filter_class = DMCAdExRegimeFilter if controller == "DMC AdEx-HMM-RL" else DMCRegimeFilter
    regime_filter = filter_class(bank, config, initial_posterior)
    state = initial_dmc_state(episode_seed)
    current_regime = int(schedule[0])
    actual_data = mujoco.MjData(bank.models[current_regime])
    set_data_state(bank.models[current_regime], actual_data, state)
    force_noise = rng.normal(0.0, config.external_force_std_n, config.horizon_steps)
    if scenario in ("impulse_only", "transition_and_impulse"):
        signs = np.resize(np.array([1.0, -1.0]), len(config.switch_steps))
        for index, switch in enumerate(config.switch_steps):
            force_noise[switch] += signs[index] * config.switch_force_n

    failed = False
    records = []
    for step in range(config.horizon_steps):
        true_regime = int(schedule[step])
        if true_regime != current_regime:
            old_time = float(actual_data.time)
            current_regime = true_regime
            actual_data = mujoco.MjData(bank.models[current_regime])
            set_data_state(bank.models[current_regime], actual_data, state, old_time)
        posterior_before = regime_filter.posterior.copy()
        action = _controller_action(
            controller, state, posterior_before, true_regime, policies
        )
        next_state = dmc_step(
            bank.models[current_regime],
            actual_data,
            action,
            float(force_noise[step]),
        )
        posterior = regime_filter.update(state, action, next_state)
        reward = dmc_balance_reward(next_state, action)
        newly_failed = (
            abs(np.rad2deg(next_state[2])) > config.failure_angle_deg
            or abs(next_state[0]) > config.failure_position_m
        )
        failed = failed or bool(newly_failed)
        row = {
            "scenario": scenario,
            "model": controller,
            "episode_seed": episode_seed,
            "step": step,
            "time_s": step * float(bank.models[0].opt.timestep),
            "true_regime": true_regime,
            "regime_name": regimes[true_regime].name,
            "position_m": float(next_state[0]),
            "velocity_m_s": float(next_state[1]),
            "angle_deg": float(np.rad2deg(next_state[2])),
            "angular_velocity_deg_s": float(np.rad2deg(next_state[3])),
            "action": action,
            "reward": reward,
            "failed": failed,
            "filter_surprise": float(regime_filter.last_surprise),
            "adex_event": bool(regime_filter.last_event),
            "adex_v": float(getattr(regime_filter, "v", np.nan)),
            "adex_w": float(getattr(regime_filter, "w", np.nan)),
        }
        for index, regime in enumerate(regimes):
            row[f"posterior_{regime.name}"] = float(posterior[index])
        records.append(row)
        state = next_state
    return pd.DataFrame(records)


def _first_sustained(mask: np.ndarray, hold: int) -> float:
    if len(mask) < hold:
        return np.nan
    hits = np.flatnonzero(
        np.convolve(mask.astype(int), np.ones(hold, dtype=int), "valid") == hold
    )
    return float(hits[0]) if hits.size else np.nan


def summarize_dmc_episode(
    trajectory: pd.DataFrame,
    config: DMCConfig,
    regimes: tuple[DMCRegime, ...] = DMC_REGIMES,
) -> list[dict[str, float | int | str]]:
    rows = []
    scenario = str(trajectory["scenario"].iloc[0])
    controller = str(trajectory["model"].iloc[0])
    posterior_columns = [f"posterior_{regime.name}" for regime in regimes]
    for switch_index, switch in enumerate(config.switch_steps, start=1):
        window = trajectory.iloc[switch : switch + config.evaluation_window_steps]
        true_index = 0 if scenario == "impulse_only" else switch_index
        inferred = np.argmax(window[posterior_columns].to_numpy(), axis=1)
        detection = np.nan
        if controller in DMC_ADAPTIVE_MODELS and scenario != "impulse_only":
            detection = _first_sustained(
                window[f"posterior_{regimes[true_index].name}"].to_numpy()
                >= config.posterior_detection_threshold,
                config.posterior_detection_hold_steps,
            )
        rows.append(
            {
                "scenario": scenario,
                "model": controller,
                "episode_seed": int(trajectory["episode_seed"].iloc[0]),
                "switch_index": switch_index,
                "new_regime": regimes[true_index].name,
                "failure_rate": float(window["failed"].any()),
                "dmc_return": float(window["reward"].sum()),
                "angle_RMSE_deg": float(np.sqrt(np.mean(window["angle_deg"] ** 2))),
                "peak_angle_deg": float(np.max(np.abs(window["angle_deg"]))),
                "detection_steps": detection,
                "false_mode_rate": float(np.mean(inferred != true_index)),
                "adex_events": int(window["adex_event"].sum()),
            }
        )
    return rows


def aggregate_dmc_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    result = (
        metrics.groupby(["scenario", "model", "new_regime"], sort=False)
        .agg(
            failure_rate=("failure_rate", "mean"),
            dmc_return=("dmc_return", "mean"),
            angle_RMSE_deg=("angle_RMSE_deg", "mean"),
            peak_angle_deg=("peak_angle_deg", "mean"),
            detection_success=("detection_steps", lambda values: values.notna().mean()),
            detection_steps=("detection_steps", "mean"),
            false_mode_rate=("false_mode_rate", "mean"),
            adex_events=("adex_events", "mean"),
        )
        .reset_index()
    )
    nonadaptive = ~result["model"].isin(DMC_ADAPTIVE_MODELS)
    result.loc[
        nonadaptive,
        ["detection_success", "detection_steps", "false_mode_rate", "adex_events"],
    ] = np.nan
    return result


def paired_dmc_comparisons(metrics: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 9000)
    rows = []
    selected = metrics.loc[metrics["model"].isin(DMC_ADAPTIVE_MODELS)]
    for (scenario, regime), group in selected.groupby(["scenario", "new_regime"], sort=False):
        for metric, direction in (
            ("dmc_return", "higher"),
            ("angle_RMSE_deg", "lower"),
            ("false_mode_rate", "lower"),
        ):
            pivot = group.pivot_table(
                index="episode_seed", columns="model", values=metric, aggfunc="mean"
            )
            if direction == "higher":
                differences = pivot["DMC AdEx-HMM-RL"] - pivot["DMC Adaptive HMM-RL"]
            else:
                differences = pivot["DMC Adaptive HMM-RL"] - pivot["DMC AdEx-HMM-RL"]
            indices = rng.integers(0, len(differences), (3000, len(differences)))
            draws = differences.to_numpy()[indices].mean(axis=1)
            rows.append(
                {
                    "scenario": scenario,
                    "regime": regime,
                    "metric": metric,
                    "n_pairs": len(differences),
                    "mean_improvement": float(differences.mean()),
                    "ci_low": float(np.percentile(draws, 2.5)),
                    "ci_high": float(np.percentile(draws, 97.5)),
                    "probability_positive": float(np.mean(draws > 0)),
                }
            )
        if scenario != "impulse_only":
            detection = group.pivot_table(
                index="episode_seed",
                columns="model",
                values="detection_steps",
                aggfunc="mean",
            ).dropna()
            if len(detection):
                differences = detection["DMC Adaptive HMM-RL"] - detection["DMC AdEx-HMM-RL"]
                indices = rng.integers(0, len(differences), (3000, len(differences)))
                draws = differences.to_numpy()[indices].mean(axis=1)
                rows.append(
                    {
                        "scenario": scenario,
                        "regime": regime,
                        "metric": "detection_steps",
                        "n_pairs": len(differences),
                        "mean_improvement": float(differences.mean()),
                        "ci_low": float(np.percentile(draws, 2.5)),
                        "ci_high": float(np.percentile(draws, 97.5)),
                        "probability_positive": float(np.mean(draws > 0)),
                    }
                )
    return pd.DataFrame(rows)


def save_dmc_figures(
    output: Path,
    trajectories: pd.DataFrame,
    aggregate: pd.DataFrame,
    history: pd.DataFrame,
    config: DMCConfig,
) -> None:
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    colors = dict(zip(DMC_MODELS, plt.cm.tab10(np.linspace(0, 0.9, len(DMC_MODELS)))))
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=False)
    for policy, group in history.groupby("policy"):
        axes[0].plot(group["iteration"], group["elite_mean_return"], label=policy)
    axes[0].set_ylabel("DMC training return")
    axes[0].legend(ncol=3, fontsize=8)
    seed = int(trajectories["episode_seed"].min())
    example = trajectories.loc[
        (trajectories["scenario"] == "transition_only")
        & (trajectories["episode_seed"] == seed)
    ]
    for model in DMC_MODELS:
        frame = example.loc[example["model"] == model]
        axes[1].plot(frame["time_s"], frame["angle_deg"], label=model, color=colors[model])
    for switch in config.switch_steps:
        axes[1].axvline(switch * 0.01, color="black", ls=":")
    axes[1].axhline(config.failure_angle_deg, color="tab:red", ls="--", lw=1)
    axes[1].axhline(-config.failure_angle_deg, color="tab:red", ls="--", lw=1)
    axes[1].set_ylabel("Pole angle (deg)")
    axes[1].set_xlabel("Time (s)")
    axes[1].legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "01_dmc_training_and_trajectory.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    for axis, scenario in zip(axes, DMC_SCENARIOS):
        selected = aggregate.loc[aggregate["scenario"] == scenario]
        names = list(dict.fromkeys(selected["new_regime"]))
        x = np.arange(len(names))
        width = 0.13
        for index, model in enumerate(DMC_MODELS):
            values = (
                selected.loc[selected["model"] == model]
                .set_index("new_regime")
                .reindex(names)["failure_rate"]
            )
            axis.bar(x + (index - 2.5) * width, values, width, color=colors[model], label=model)
        axis.set_xticks(x)
        axis.set_xticklabels(names, rotation=20, ha="right")
        axis.set_title(scenario.replace("_", " "))
        axis.set_ylim(0, 1.05)
    axes[0].set_ylabel("Failure rate in 125-step window")
    axes[-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    fig.savefig(figures / "02_dmc_failure_rates.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _write_dmc_summary(
    output: Path,
    aggregate: pd.DataFrame,
    paired: pd.DataFrame,
    experiment: DMCExperimentConfig,
) -> None:
    def result(scenario: str, model: str, regime: str, metric: str) -> float:
        values = aggregate.loc[
            (aggregate["scenario"] == scenario)
            & (aggregate["model"] == model)
            & (aggregate["new_regime"] == regime),
            metric,
        ]
        return float(values.iloc[0])

    frozen_failure = result(
        "transition_only", "DMC Frozen RL", "reversed_actuator", "failure_rate"
    )
    randomized_failure = result(
        "transition_only",
        "DMC Domain-randomized RL",
        "reversed_actuator",
        "failure_rate",
    )
    robust_failure = result(
        "transition_only",
        "DMC All-regime robust RL",
        "reversed_actuator",
        "failure_rate",
    )
    adaptive_failure = result(
        "transition_only", "DMC AdEx-HMM-RL", "reversed_actuator", "failure_rate"
    )
    hmm_combined_long = result(
        "transition_and_impulse",
        "DMC Adaptive HMM-RL",
        "long_heavy",
        "detection_steps",
    )
    adex_combined_long = result(
        "transition_and_impulse",
        "DMC AdEx-HMM-RL",
        "long_heavy",
        "detection_steps",
    )
    hmm_impulse_false = result(
        "impulse_only", "DMC Adaptive HMM-RL", "nominal", "false_mode_rate"
    )
    adex_impulse_false = result(
        "impulse_only", "DMC AdEx-HMM-RL", "nominal", "false_mode_rate"
    )
    lines = [
        "# DMC CartPole transition-shift benchmark\n",
        "이 실험은 공식 DeepMind Control Suite `cartpole/balance` XML, MuJoCo RK4 "
        "integration, dense balance reward를 사용합니다. regime 전환은 state를 "
        "연속적으로 인계하면서 MuJoCo model parameter만 바꿉니다.\n",
        f"정책 학습 seed는 {experiment.training_seed} 계열, policy validation은 "
        f"{experiment.validation_seed} 계열, 최종 {experiment.episodes}개 holdout은 "
        f"{experiment.evaluation_seed}부터이며 서로 겹치지 않습니다.\n",
        "## 핵심 결과\n",
        f"- `transition_only/reversed_actuator`에서 Frozen RL {frozen_failure:.0%}, "
        f"Domain-randomized RL {randomized_failure:.0%}, reversal을 학습에서 본 "
        f"All-regime RL도 {robust_failure:.0%} 실패했습니다. AdEx-HMM-RL은 "
        f"{adaptive_failure:.0%} 실패했습니다.",
        f"- `transition_and_impulse/long_heavy` 검출은 fixed-hazard HMM "
        f"{hmm_combined_long:.1f} step에서 AdEx-HMM {adex_combined_long:.1f} step으로 "
        "빨라졌습니다.",
        f"- 전이가 없는 impulse-only false-mode는 {hmm_impulse_false:.2%}에서 "
        f"{adex_impulse_false:.2%}로 증가했습니다. AdEx는 빠른 hazard opening과 "
        "오탐 사이의 trade-off입니다.",
        "- 가장 강한 결론은 AdEx의 보편적 우위가 아니라, 상반된 transition "
        "kernel에서 causal mode inference가 memoryless stationary policy의 실패를 "
        "피한다는 것입니다.\n",
        "## 결과\n",
        "| Scenario | Model | Regime | Failure | DMC return/125 | Angle RMSE | Detection | False-mode |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate.itertuples(index=False):
        detection = "-" if not np.isfinite(row.detection_steps) else f"{row.detection_steps:.1f}"
        false_mode = "-" if not np.isfinite(row.false_mode_rate) else f"{row.false_mode_rate:.3f}"
        lines.append(
            f"| {row.scenario} | {row.model} | {row.new_regime} | {row.failure_rate:.3f} | "
            f"{row.dmc_return:.1f} | {row.angle_RMSE_deg:.2f} | {detection} | {false_mode} |"
        )
    lines.extend(
        [
            "\n## 해석 범위\n",
            "- Frozen/Domain-randomized/All-regime RL은 DMC rollout return으로 CEM 학습한 고정 linear policy입니다.",
            "- Domain randomization은 positive motor gear만 보고 polarity reversal은 holdout fault입니다.",
            "- All-regime policy는 reversal까지 학습하지만 하나의 memoryless mapping을 사용합니다.",
            "- Adaptive 방법은 후보 MuJoCo model과 regime별 expert를 사전에 압니다. zero-shot model learning 주장이 아닙니다.",
            "- 모든 filter update는 transition을 관측한 뒤 수행되어 다음 action부터만 사용됩니다.",
            "- AdEx gate는 별도 seed 8500--8507에서 long/heavy latency, impulse-only "
            "false-mode, event 수를 함께 평가해 선택했습니다.",
            "- 따라서 결과는 정식 DMC physics 위의 structured online mode inference 검증이며 PPO/SAC/RNN 전체를 대표하지 않습니다.",
            "\n## AdEx vs fixed-hazard HMM paired bootstrap\n",
            "양수는 AdEx-HMM 개선 방향입니다.\n",
            "| Scenario | Regime | Metric | N | Improvement | 95% CI | P(positive) |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in paired.itertuples(index=False):
        lines.append(
            f"| {row.scenario} | {row.regime} | {row.metric} | {row.n_pairs} | "
            f"{row.mean_improvement:.4f} | [{row.ci_low:.4f}, {row.ci_high:.4f}] | "
            f"{row.probability_positive:.3f} |"
        )
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_dmc_transition(
    root: Path,
    config: DMCConfig = DMCConfig(),
    experiment: DMCExperimentConfig = DMCExperimentConfig(),
    regimes: tuple[DMCRegime, ...] = DMC_REGIMES,
) -> None:
    output = root / "results_dmc_transition"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "policy_checkpoint.json"
    signature = {
        "config": asdict(config),
        "experiment": asdict(experiment),
        "regimes": [asdict(regime) for regime in regimes],
    }
    policy_signature = {
        "external_force_std_n": config.external_force_std_n,
        "experiment": asdict(experiment),
        "regimes": [asdict(regime) for regime in regimes],
    }
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    else:
        checkpoint = {}
    stored_policy_signature = checkpoint.get("policy_signature")
    if stored_policy_signature is None and checkpoint.get("signature"):
        old_signature = checkpoint["signature"]
        stored_policy_signature = {
            "external_force_std_n": old_signature["config"]["external_force_std_n"],
            "experiment": old_signature["experiment"],
            "regimes": old_signature["regimes"],
        }
    if stored_policy_signature == policy_signature:
        policies = {key: np.asarray(value) for key, value in checkpoint["policies"].items()}
        history = pd.DataFrame(checkpoint["history"])
    else:
        policies, history = train_dmc_policy_bank(config, experiment, regimes)
        checkpoint = {
            "signature": signature,
            "policy_signature": policy_signature,
            "policies": {key: value.tolist() for key, value in policies.items()},
            "history": history.to_dict(orient="records"),
        }
        checkpoint_path.write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")

    bank = DMCModelBank(regimes)
    metrics_rows = []
    retained = []
    for scenario in DMC_SCENARIOS:
        for episode_index in range(experiment.episodes):
            seed = experiment.evaluation_seed + episode_index
            for controller in DMC_MODELS:
                trajectory = simulate_dmc_episode(
                    controller, scenario, seed, policies, config, regimes, bank
                )
                metrics_rows.extend(summarize_dmc_episode(trajectory, config, regimes))
                if episode_index == 0:
                    retained.append(trajectory)
    trajectories = pd.concat(retained, ignore_index=True)
    metrics = pd.DataFrame(metrics_rows)
    aggregate = aggregate_dmc_metrics(metrics)
    paired = paired_dmc_comparisons(metrics, experiment.evaluation_seed)
    history.to_csv(output / "training_curves.csv", index=False)
    trajectories.to_csv(output / "representative_trajectories.csv", index=False)
    metrics.to_csv(output / "episode_switch_metrics.csv", index=False)
    aggregate.to_csv(output / "aggregate_metrics.csv", index=False)
    paired.to_csv(output / "adex_vs_hmm_paired.csv", index=False)
    metadata = {
        **signature,
        "policies": {key: value.tolist() for key, value in policies.items()},
        "dmc_domain": "cartpole",
        "dmc_task": "balance",
        "mujoco_timestep_s": float(bank.models[0].opt.timestep),
        "dm_control_version": version("dm-control"),
        "mujoco_version": mujoco.__version__,
        "official_dmc_xml": True,
        "official_dense_reward": True,
        "causal_filtering": True,
    }
    (output / "experiment.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    save_dmc_figures(output, trajectories, aggregate, history, config)
    _write_dmc_summary(output, aggregate, paired, experiment)
    print("\nDMC transition-shift results")
    print(aggregate.to_string(index=False))
    print(f"\nResults written to {output}")
