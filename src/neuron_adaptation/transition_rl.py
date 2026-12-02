"""RL policy-search benchmark for abrupt CartPole transition changes.

The policies in this module are learned only from rollout returns with the
cross-entropy method (CEM).  Evaluation then asks whether stationary policies,
domain randomization, or causal latent-mode inference recover after an
unannounced change in the transition kernel.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .cartpole import (
    DEFAULT_REGIMES,
    AdExGatedRegimeFilter,
    CartPoleConfig,
    CartPoleRegime,
    OnlineRegimeFilter,
    cartpole_transition,
    regime_schedule,
)


RL_MODELS = (
    "Frozen nominal RL",
    "Domain-randomized RL",
    "All-regime robust RL",
    "Adaptive HMM-RL",
    "AdEx-HMM-RL",
    "Oracle RL",
)
ADAPTIVE_RL_MODELS = ("Adaptive HMM-RL", "AdEx-HMM-RL")
SCENARIOS = ("transition_only", "impulse_only", "transition_and_impulse")

# Selected on seeds 5100--5107 using long/heavy detection latency plus an
# impulse-only false-mode/event penalty.  Final evaluation uses 6200--6263.
RL_CARTPOLE_CONFIG = replace(
    CartPoleConfig(),
    adex_threshold=0.35,
    adex_tau_v_steps=0.8,
    adex_spike_increment=2.0,
    adex_event_stay_probability=0.80,
)


@dataclass(frozen=True)
class RLExperimentConfig:
    episodes: int = 64
    evaluation_seed: int = 6200
    training_seed: int = 4100
    training_horizon_steps: int = 350
    cem_iterations: int = 28
    cem_population: int = 80
    cem_elite_fraction: float = 0.15
    cem_rollouts_per_candidate: int = 6
    switch_window_steps: int = 100


def policy_action(weights: np.ndarray, state: np.ndarray) -> float:
    """Deterministic continuous action used by every learned policy."""
    return float(np.clip(-np.dot(weights, state), -1.0, 1.0))


def _training_regime_pool(
    kind: str,
    regimes: tuple[CartPoleRegime, ...],
    rng: np.random.Generator,
    count: int,
) -> list[CartPoleRegime]:
    if kind.startswith("expert_"):
        index = int(kind.split("_")[1])
        return [regimes[index]] * count
    if kind == "domain_randomized":
        # Standard dynamics randomization covers broad positive-gain physics,
        # but does not reveal the held-out actuator-polarity fault.
        return [
            CartPoleRegime(
                "randomized",
                cart_mass=float(rng.uniform(0.55, 1.95)),
                pole_mass=float(rng.uniform(0.05, 0.24)),
                half_length=float(rng.uniform(0.22, 0.95)),
                actuator_gain=float(rng.uniform(0.60, 1.10)),
            )
            for _ in range(count)
        ]
    if kind == "all_regime":
        indices = rng.integers(0, len(regimes), size=count)
        return [regimes[int(index)] for index in indices]
    raise ValueError(f"Unknown training pool: {kind}")


def _population_returns(
    weights: np.ndarray,
    rollout_regimes: list[CartPoleRegime],
    config: CartPoleConfig,
    horizon: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized common-random-number rollouts for one CEM population."""
    population = len(weights)
    rollouts = len(rollout_regimes)
    states = rng.normal(
        0.0,
        np.array([0.04, 0.03, np.deg2rad(2.2), 0.035]),
        size=(population, rollouts, 4),
    )
    # Every candidate sees the same base initial conditions and disturbances.
    states[:] = states[0:1]
    force_noise = rng.normal(
        0.0, config.external_force_std_n, size=(rollouts, horizon)
    )
    returns = np.zeros((population, rollouts))
    alive = np.ones((population, rollouts), dtype=bool)

    regime_arrays = {
        field: np.array([getattr(regime, field) for regime in rollout_regimes])
        for field in ("cart_mass", "pole_mass", "half_length", "actuator_gain")
    }
    for step in range(horizon):
        actions = np.clip(-np.einsum("pej,pj->pe", states, weights), -1.0, 1.0)
        x, x_dot, theta, theta_dot = np.moveaxis(states, -1, 0)
        total_mass = regime_arrays["cart_mass"] + regime_arrays["pole_mass"]
        pole_mass_length = regime_arrays["pole_mass"] * regime_arrays["half_length"]
        force = (
            config.force_magnitude_n
            * regime_arrays["actuator_gain"][None, :]
            * actions
            + force_noise[None, :, step]
        )
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)
        temp = (force + pole_mass_length[None, :] * theta_dot**2 * sin_theta) / total_mass[None, :]
        theta_acc = (config.gravity * sin_theta - cos_theta * temp) / (
            regime_arrays["half_length"][None, :]
            * (
                4.0 / 3.0
                - regime_arrays["pole_mass"][None, :]
                * cos_theta**2
                / total_mass[None, :]
            )
        )
        x_acc = temp - (
            pole_mass_length[None, :] * theta_acc * cos_theta / total_mass[None, :]
        )
        x_dot = x_dot + config.dt_s * x_acc
        theta_dot = theta_dot + config.dt_s * theta_acc
        x = x + config.dt_s * x_dot
        theta = theta + config.dt_s * theta_dot
        next_states = np.stack([x, x_dot, theta, theta_dot], axis=-1)
        step_reward = (
            1.0
            - 0.08 * x**2
            - 7.0 * theta**2
            - 0.015 * actions**2
        )
        returns += alive * step_reward
        newly_failed = alive & (
            (np.abs(theta) > np.deg2rad(config.angle_failure_deg))
            | (np.abs(x) > config.position_failure_m)
        )
        returns -= newly_failed * 0.5 * (horizon - step)
        alive &= ~newly_failed
        states = np.where(alive[..., None], next_states, states)
    return returns.mean(axis=1)


def train_cem_policy(
    kind: str,
    config: CartPoleConfig,
    experiment: RLExperimentConfig,
    regimes: tuple[CartPoleRegime, ...] = DEFAULT_REGIMES,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Learn a four-parameter linear policy from environment returns only."""
    kind_offset = sum((index + 1) * ord(char) for index, char in enumerate(kind))
    rng = np.random.default_rng(experiment.training_seed + kind_offset)
    mean = np.zeros(4)
    std = np.array([2.5, 3.5, 18.0, 7.0])
    elite_count = max(4, int(experiment.cem_population * experiment.cem_elite_fraction))
    history: list[dict[str, float | int | str]] = []
    best_weights = mean.copy()
    best_score = -np.inf
    for iteration in range(experiment.cem_iterations):
        population = rng.normal(
            mean, std, size=(experiment.cem_population, len(mean))
        )
        rollout_regimes = _training_regime_pool(
            kind, regimes, rng, experiment.cem_rollouts_per_candidate
        )
        scores = _population_returns(
            population,
            rollout_regimes,
            config,
            experiment.training_horizon_steps,
            rng,
        )
        elite_indices = np.argsort(scores)[-elite_count:]
        elites = population[elite_indices]
        elite_mean = elites.mean(axis=0)
        elite_std = elites.std(axis=0) + np.array([0.02, 0.02, 0.08, 0.03])
        mean = 0.25 * mean + 0.75 * elite_mean
        std = 0.25 * std + 0.75 * elite_std
        iteration_best = int(np.argmax(scores))
        if scores[iteration_best] > best_score:
            best_score = float(scores[iteration_best])
            best_weights = population[iteration_best].copy()
        history.append(
            {
                "policy": kind,
                "iteration": iteration,
                "population_mean_return": float(scores.mean()),
                "elite_mean_return": float(scores[elite_indices].mean()),
                "best_return": float(scores.max()),
            }
        )
    # The final distribution mean is less noisy than the single best rollout.
    final_pool = np.vstack([mean, best_weights])
    validation_regimes = _training_regime_pool(
        kind, regimes, rng, max(16, experiment.cem_rollouts_per_candidate)
    )
    final_scores = _population_returns(
        final_pool,
        validation_regimes,
        config,
        experiment.training_horizon_steps,
        rng,
    )
    selected = final_pool[int(np.argmax(final_scores))]
    return selected, pd.DataFrame(history)


def train_policy_bank(
    config: CartPoleConfig,
    experiment: RLExperimentConfig,
    regimes: tuple[CartPoleRegime, ...] = DEFAULT_REGIMES,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    policies: dict[str, np.ndarray] = {}
    histories = []
    for index in range(len(regimes)):
        key = f"expert_{index}"
        policies[key], history = train_cem_policy(key, config, experiment, regimes)
        histories.append(history)
    for key in ("domain_randomized", "all_regime"):
        policies[key], history = train_cem_policy(key, config, experiment, regimes)
        histories.append(history)
    return policies, pd.concat(histories, ignore_index=True)


def _scenario_schedule(
    scenario: str, config: CartPoleConfig
) -> np.ndarray:
    if scenario == "impulse_only":
        return np.zeros(config.horizon_steps, dtype=int)
    return regime_schedule(config)


def _model_action(
    model: str,
    state: np.ndarray,
    posterior: np.ndarray,
    true_regime: int,
    policies: dict[str, np.ndarray],
) -> float:
    if model == "Frozen nominal RL":
        return policy_action(policies["expert_0"], state)
    if model == "Domain-randomized RL":
        return policy_action(policies["domain_randomized"], state)
    if model == "All-regime robust RL":
        return policy_action(policies["all_regime"], state)
    expert_actions = np.array(
        [policy_action(policies[f"expert_{index}"], state) for index in range(len(DEFAULT_REGIMES))]
    )
    if model in ADAPTIVE_RL_MODELS:
        return float(np.dot(posterior, expert_actions))
    if model == "Oracle RL":
        return float(expert_actions[true_regime])
    raise ValueError(f"Unknown model: {model}")


def simulate_rl_episode(
    model: str,
    scenario: str,
    episode_seed: int,
    policies: dict[str, np.ndarray],
    config: CartPoleConfig,
    regimes: tuple[CartPoleRegime, ...] = DEFAULT_REGIMES,
) -> pd.DataFrame:
    """Evaluate one learned controller with causal mode inference."""
    rng = np.random.default_rng(episode_seed)
    schedule = _scenario_schedule(scenario, config)
    initial_posterior = np.zeros(len(regimes))
    initial_posterior[0] = 1.0
    filter_class = AdExGatedRegimeFilter if model == "AdEx-HMM-RL" else OnlineRegimeFilter
    regime_filter = filter_class(regimes, config, initial_posterior)
    state = rng.normal(0.0, [0.035, 0.025, np.deg2rad(1.8), 0.025])
    forces = rng.normal(0.0, config.external_force_std_n, config.horizon_steps)
    if scenario in ("impulse_only", "transition_and_impulse"):
        signs = np.resize(np.array([1.0, -1.0]), len(config.switch_steps))
        for index, switch in enumerate(config.switch_steps):
            forces[switch] += signs[index] * config.switch_impulse_n

    failed = False
    records: list[dict[str, float | int | str | bool]] = []
    for step in range(config.horizon_steps):
        true_regime = int(schedule[step])
        action = _model_action(
            model, state, regime_filter.posterior.copy(), true_regime, policies
        )
        if failed:
            next_state = state.copy()
        else:
            next_state = cartpole_transition(
                state,
                action,
                regimes[true_regime],
                config,
                external_force_n=float(forces[step]),
            )
        posterior = regime_filter.update(state, action, next_state)
        newly_failed = (
            abs(next_state[2]) > np.deg2rad(config.angle_failure_deg)
            or abs(next_state[0]) > config.position_failure_m
        )
        failed = failed or bool(newly_failed)
        reward = 0.0 if failed else float(
            1.0
            - 0.08 * next_state[0] ** 2
            - 7.0 * next_state[2] ** 2
            - 0.015 * action**2
        )
        row: dict[str, float | int | str | bool] = {
            "scenario": scenario,
            "model": model,
            "episode_seed": episode_seed,
            "step": step,
            "time_s": step * config.dt_s,
            "true_regime": true_regime,
            "regime_name": regimes[true_regime].name,
            "position_m": float(next_state[0]),
            "angle_deg": float(np.rad2deg(next_state[2])),
            "action": action,
            "reward": reward,
            "failed": failed,
            "adex_event": bool(regime_filter.last_event),
            "adex_v": float(getattr(regime_filter, "v", np.nan)),
            "adex_w": float(getattr(regime_filter, "w", np.nan)),
        }
        for index, regime in enumerate(regimes):
            row[f"posterior_{regime.name}"] = float(posterior[index])
        records.append(row)
        state = next_state
    return pd.DataFrame(records)


def _first_sustained(mask: np.ndarray, hold: int = 3) -> float:
    if len(mask) < hold:
        return np.nan
    hits = np.flatnonzero(
        np.convolve(mask.astype(int), np.ones(hold, dtype=int), mode="valid") == hold
    )
    return float(hits[0]) if hits.size else np.nan


def summarize_rl_episode(
    trajectory: pd.DataFrame,
    config: CartPoleConfig,
    regimes: tuple[CartPoleRegime, ...] = DEFAULT_REGIMES,
) -> list[dict[str, float | int | str | bool]]:
    rows = []
    scenario = str(trajectory["scenario"].iloc[0])
    model = str(trajectory["model"].iloc[0])
    posterior_columns = [f"posterior_{regime.name}" for regime in regimes]
    for switch_index, switch in enumerate(config.switch_steps, start=1):
        stop = min(len(trajectory), switch + 100)
        window = trajectory.iloc[switch:stop]
        inferred = np.argmax(window[posterior_columns].to_numpy(), axis=1)
        true_index = 0 if scenario == "impulse_only" else switch_index
        detection = np.nan
        if model in ADAPTIVE_RL_MODELS and scenario != "impulse_only":
            detection = _first_sustained(
                window[f"posterior_{regimes[true_index].name}"].to_numpy() >= 0.8
            )
        false_mode_rate = float(np.mean(inferred != true_index))
        rows.append(
            {
                "scenario": scenario,
                "model": model,
                "episode_seed": int(trajectory["episode_seed"].iloc[0]),
                "switch_index": switch_index,
                "new_regime": regimes[true_index].name,
                "failure_rate": float(window["failed"].any()),
                "return_100": float(window["reward"].sum()),
                "angle_RMSE_deg": float(np.sqrt(np.mean(window["angle_deg"] ** 2))),
                "peak_angle_deg": float(np.max(np.abs(window["angle_deg"]))),
                "detection_steps": detection,
                "false_mode_rate": false_mode_rate,
                "adex_events": int(window["adex_event"].sum()),
            }
        )
    return rows


def _bootstrap_difference(
    left: np.ndarray,
    right: np.ndarray,
    rng: np.random.Generator,
    samples: int = 3000,
) -> tuple[float, float, float, float]:
    difference = np.asarray(left) - np.asarray(right)
    indices = rng.integers(0, len(difference), size=(samples, len(difference)))
    draws = difference[indices].mean(axis=1)
    return (
        float(difference.mean()),
        float(np.percentile(draws, 2.5)),
        float(np.percentile(draws, 97.5)),
        float(np.mean(draws > 0)),
    )


def aggregate_rl_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        metrics.groupby(["scenario", "model", "new_regime"], sort=False)
        .agg(
            failure_rate=("failure_rate", "mean"),
            return_100=("return_100", "mean"),
            angle_RMSE_deg=("angle_RMSE_deg", "mean"),
            peak_angle_deg=("peak_angle_deg", "mean"),
            detection_success=("detection_steps", lambda values: values.notna().mean()),
            detection_steps=("detection_steps", "mean"),
            false_mode_rate=("false_mode_rate", "mean"),
            adex_events=("adex_events", "mean"),
        )
        .reset_index()
    )
    grouped.loc[~grouped["model"].isin(ADAPTIVE_RL_MODELS), ["detection_success", "detection_steps", "false_mode_rate", "adex_events"]] = np.nan
    return grouped


def paired_rl_comparisons(metrics: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 9000)
    rows = []
    for scenario in SCENARIOS:
        selected = metrics.loc[
            (metrics["scenario"] == scenario)
            & metrics["model"].isin(("Adaptive HMM-RL", "AdEx-HMM-RL"))
        ]
        for regime, group in selected.groupby("new_regime", sort=False):
            for metric, positive_direction in (
                ("return_100", "higher"),
                ("angle_RMSE_deg", "lower"),
                ("false_mode_rate", "lower"),
            ):
                # In the impulse-only control all three switch locations have
                # the same nominal regime label.  Pair episodes after averaging
                # their three matched disturbance windows.
                pivot = group.pivot_table(
                    index="episode_seed",
                    columns="model",
                    values=metric,
                    aggfunc="mean",
                )
                if positive_direction == "higher":
                    left, right = pivot["AdEx-HMM-RL"], pivot["Adaptive HMM-RL"]
                else:
                    left, right = pivot["Adaptive HMM-RL"], pivot["AdEx-HMM-RL"]
                mean, low, high, probability = _bootstrap_difference(
                    left.to_numpy(), right.to_numpy(), rng
                )
                rows.append(
                    {
                        "scenario": scenario,
                        "regime": regime,
                        "metric": metric,
                        "n_pairs": len(pivot),
                        "mean_improvement": mean,
                        "ci_low": low,
                        "ci_high": high,
                        "probability_positive": probability,
                    }
                )
            if scenario != "impulse_only":
                detection = group.pivot_table(
                    index="episode_seed",
                    columns="model",
                    values="detection_steps",
                    aggfunc="mean",
                )
                success = (
                    group.assign(detected=group["detection_steps"].notna().astype(float))
                    .pivot_table(
                        index="episode_seed",
                        columns="model",
                        values="detected",
                        aggfunc="mean",
                    )
                )
                mean, low, high, probability = _bootstrap_difference(
                    success["AdEx-HMM-RL"].to_numpy(),
                    success["Adaptive HMM-RL"].to_numpy(),
                    rng,
                )
                rows.append(
                    {
                        "scenario": scenario,
                        "regime": regime,
                        "metric": "detection_success",
                        "n_pairs": len(success),
                        "mean_improvement": mean,
                        "ci_low": low,
                        "ci_high": high,
                        "probability_positive": probability,
                    }
                )
                common = detection.dropna()
                if len(common):
                    mean, low, high, probability = _bootstrap_difference(
                        common["Adaptive HMM-RL"].to_numpy(),
                        common["AdEx-HMM-RL"].to_numpy(),
                        rng,
                    )
                    rows.append(
                        {
                            "scenario": scenario,
                            "regime": regime,
                            "metric": "detection_steps",
                            "n_pairs": len(common),
                            "mean_improvement": mean,
                            "ci_low": low,
                            "ci_high": high,
                            "probability_positive": probability,
                        }
                    )
    return pd.DataFrame(rows)


def save_rl_figures(
    output: Path,
    trajectories: pd.DataFrame,
    aggregate: pd.DataFrame,
    history: pd.DataFrame,
    config: CartPoleConfig,
) -> None:
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    colors = dict(zip(RL_MODELS, plt.cm.tab10(np.linspace(0, 0.9, len(RL_MODELS)))))

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for policy, group in history.groupby("policy"):
        axes[0].plot(group["iteration"], group["elite_mean_return"], label=policy)
    axes[0].set_ylabel("CEM elite return")
    axes[0].legend(ncol=3, fontsize=8)
    scenario = "transition_only"
    seed = int(trajectories["episode_seed"].min())
    example = trajectories.loc[
        (trajectories["scenario"] == scenario)
        & (trajectories["episode_seed"] == seed)
    ]
    for model in RL_MODELS:
        frame = example.loc[example["model"] == model]
        axes[1].plot(frame["time_s"], frame["angle_deg"], label=model, color=colors[model])
    for switch in config.switch_steps:
        axes[1].axvline(switch * config.dt_s, color="black", ls=":")
    axes[1].set_ylabel("Pole angle (deg)")
    axes[1].set_xlabel("Time (s)")
    axes[1].legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "01_training_and_trajectory.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7), sharey=True)
    for axis, scenario in zip(axes, SCENARIOS):
        selected = aggregate.loc[aggregate["scenario"] == scenario]
        regimes = list(dict.fromkeys(selected["new_regime"]))
        x = np.arange(len(regimes))
        width = 0.13
        for index, model in enumerate(RL_MODELS):
            values = (
                selected.loc[selected["model"] == model]
                .set_index("new_regime")
                .reindex(regimes)["failure_rate"]
            )
            axis.bar(x + (index - 2.5) * width, values, width, label=model, color=colors[model])
        axis.set_xticks(x)
        axis.set_xticklabels(regimes, rotation=20, ha="right")
        axis.set_title(scenario.replace("_", " "))
        axis.set_ylim(0, 1.05)
    axes[0].set_ylabel("Failure rate within 100 steps")
    axes[-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    fig.savefig(figures / "02_scenario_failure_rates.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    adaptive = aggregate.loc[aggregate["model"].isin(ADAPTIVE_RL_MODELS)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for model in ADAPTIVE_RL_MODELS:
        frame = adaptive.loc[(adaptive["scenario"] == "transition_only") & (adaptive["model"] == model)]
        axes[0].plot(frame["new_regime"], frame["detection_steps"], marker="o", label=model)
        frame = adaptive.loc[(adaptive["scenario"] == "impulse_only") & (adaptive["model"] == model)]
        axes[1].plot(frame["new_regime"], frame["false_mode_rate"], marker="o", label=model)
    axes[0].set_ylabel("Detection latency (steps)")
    axes[0].set_title("Transition only")
    axes[1].set_ylabel("False-mode rate")
    axes[1].set_title("Impulse only (no transition)")
    for axis in axes:
        axis.tick_params(axis="x", rotation=20)
        axis.legend()
    fig.tight_layout()
    fig.savefig(figures / "03_detection_specificity.png", dpi=180)
    plt.close(fig)


def _write_rl_summary(
    output: Path,
    aggregate: pd.DataFrame,
    paired: pd.DataFrame,
    policies: dict[str, np.ndarray],
    experiment: RLExperimentConfig,
) -> None:
    def result(scenario: str, model: str, regime: str, metric: str) -> float:
        row = aggregate.loc[
            (aggregate["scenario"] == scenario)
            & (aggregate["model"] == model)
            & (aggregate["new_regime"] == regime),
            metric,
        ]
        return float(row.iloc[0])

    fixed_failure = result(
        "transition_only", "Frozen nominal RL", "reversed_actuator", "failure_rate"
    )
    randomized_failure = result(
        "transition_only", "Domain-randomized RL", "reversed_actuator", "failure_rate"
    )
    robust_failure = result(
        "transition_only", "All-regime robust RL", "reversed_actuator", "failure_rate"
    )
    adaptive_failure = result(
        "transition_only", "AdEx-HMM-RL", "reversed_actuator", "failure_rate"
    )
    hmm_long_detection = result(
        "transition_only", "Adaptive HMM-RL", "long_heavy", "detection_steps"
    )
    adex_long_detection = result(
        "transition_only", "AdEx-HMM-RL", "long_heavy", "detection_steps"
    )
    hmm_impulse_false = result(
        "impulse_only", "Adaptive HMM-RL", "nominal", "false_mode_rate"
    )
    adex_impulse_false = result(
        "impulse_only", "AdEx-HMM-RL", "nominal", "false_mode_rate"
    )
    lines = [
        "# Fast adaptation to transition-kernel shifts\n",
        f"{experiment.episodes}개의 완전 분리된 holdout episode에서 CEM policy-search RL을 "
        "학습·평가했습니다. 모든 평가 controller는 동일 noise와 초기조건을 사용하며, "
        "adaptive controller의 transition 관측은 다음 action부터만 반영됩니다.\n",
        "## 핵심 결과\n",
        f"- `transition_only/reversed_actuator`에서 Frozen RL {fixed_failure:.0%}, "
        f"Domain-randomized RL {randomized_failure:.0%}, reversal을 학습에서 본 "
        f"All-regime RL도 {robust_failure:.0%} 실패했습니다. AdEx-HMM-RL은 "
        f"{adaptive_failure:.0%} 실패했습니다.",
        f"- 애매한 `long_heavy` 전이의 평균 검출은 fixed-hazard HMM "
        f"{hmm_long_detection:.1f} step, AdEx-HMM {adex_long_detection:.1f} step입니다.",
        f"- 그 대가로 전이가 없는 impulse-only 오분류는 {hmm_impulse_false:.2%}에서 "
        f"{adex_impulse_false:.2%}로 늘었습니다. AdEx gate는 무조건적 우위가 아니라 "
        "빠른 hazard opening과 오탐 사이의 trade-off입니다.",
        "- 따라서 가장 강한 결론은 AdEx 자체의 보편적 우위가 아니라, 상반된 "
        "transition mode에서 causal latent-mode inference가 stationary RL의 실패를 "
        "피한다는 것입니다.\n",
        "## 전체 결과\n",
        "| Scenario | Model | Regime | Failure | Return/100 | Angle RMSE | Detection | False-mode |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate.itertuples(index=False):
        detection = "-" if not np.isfinite(row.detection_steps) else f"{row.detection_steps:.1f}"
        false_mode = "-" if not np.isfinite(row.false_mode_rate) else f"{row.false_mode_rate:.3f}"
        lines.append(
            f"| {row.scenario} | {row.model} | {row.new_regime} | {row.failure_rate:.3f} | "
            f"{row.return_100:.1f} | {row.angle_RMSE_deg:.2f} | {detection} | {false_mode} |"
        )
    lines.extend(
        [
            "\n## 실험 논리\n",
            "- `transition_only`: 외력 impulse 없이 transition kernel만 바뀝니다. 주 실험입니다.",
            "- `impulse_only`: transition은 nominal로 유지하고 같은 impulse만 줍니다. change detector의 특이도 대조군입니다.",
            "- `transition_and_impulse`: 기존 설정과 같은 복합 조건입니다.",
            "- Frozen/Domain-randomized/All-regime RL은 episode 중 파라미터가 고정된 stationary policy입니다.",
            "- HMM-RL과 AdEx-HMM-RL은 같은 regime별 RL expert와 같은 likelihood를 사용하고, AdEx gate 유무만 다릅니다.",
            "- Oracle RL은 실제 regime label을 받는 상한선입니다.",
            "- AdEx gate는 validation seed 5100--5107에서 `long_heavy` 검출 지연, "
            "impulse-only false-mode, event 수를 함께 최소화해 선택했고, 최종 평가 "
            "seed 6200--6263은 tuning에 사용하지 않았습니다.",
            "\n## 해석 시 주의\n",
            "- 이 결과가 뒷받침하는 주장은 ‘모든 기존 RL이 실패한다’가 아니라, observation만으로 구분할 수 없는 "
            "transition mode에서 고정 stationary policy가 빠른 재식별 없이 실패할 수 있다는 것입니다.",
            "- Domain randomization은 양의 actuator gain 범위로 학습했고 polarity reversal은 holdout fault입니다. "
            "All-regime robust RL은 reversal까지 보았지만 하나의 memoryless policy로 상반된 action mapping을 동시에 표현할 수 없습니다.",
            "- Adaptive 방법은 후보 dynamics와 regime별 expert를 사전에 알고 있습니다. 따라서 zero-shot dynamics learning이 아니라 "
            "online latent transition inference 실험입니다.",
            "\n## 학습된 policy weight\n",
        ]
    )
    for name, weights in policies.items():
        lines.append(f"- `{name}`: {np.round(weights, 4).tolist()}")
    lines.extend(
        [
            "\n## AdEx vs fixed-hazard HMM paired bootstrap\n",
            "양수는 항상 AdEx-HMM-RL 개선을 뜻합니다.\n",
            "| Scenario | Regime | Metric | Mean improvement | 95% CI | P(positive) |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for row in paired.itertuples(index=False):
        lines.append(
            f"| {row.scenario} | {row.regime} | {row.metric} | {row.mean_improvement:.4f} | "
            f"[{row.ci_low:.4f}, {row.ci_high:.4f}] | {row.probability_positive:.3f} |"
        )
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_transition_rl(
    root: Path,
    config: CartPoleConfig = RL_CARTPOLE_CONFIG,
    experiment: RLExperimentConfig = RLExperimentConfig(),
    regimes: tuple[CartPoleRegime, ...] = DEFAULT_REGIMES,
) -> None:
    output = root / "results_transition_rl"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "policy_checkpoint.json"
    policy_config_fields = (
        "dt_s",
        "gravity",
        "force_magnitude_n",
        "external_force_std_n",
        "angle_failure_deg",
        "position_failure_m",
    )
    policy_training_config = {
        field: getattr(config, field) for field in policy_config_fields
    }
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        stored_policy_config = checkpoint.get("policy_training_config")
        if stored_policy_config is None:
            stored_policy_config = {
                field: checkpoint["cartpole_config"][field]
                for field in policy_config_fields
            }
        matches = (
            stored_policy_config == policy_training_config
            and checkpoint.get("experiment_config") == asdict(experiment)
            and checkpoint.get("regimes") == [asdict(regime) for regime in regimes]
        )
    else:
        matches = False
    if matches:
        policies = {
            key: np.asarray(value, dtype=float)
            for key, value in checkpoint["policies"].items()
        }
        training_history = pd.DataFrame(checkpoint["training_history"])
    else:
        policies, training_history = train_policy_bank(config, experiment, regimes)
        checkpoint = {
            "cartpole_config": asdict(config),
            "policy_training_config": policy_training_config,
            "experiment_config": asdict(experiment),
            "regimes": [asdict(regime) for regime in regimes],
            "policies": {key: value.tolist() for key, value in policies.items()},
            "training_history": training_history.to_dict(orient="records"),
        }
        checkpoint_path.write_text(
            json.dumps(checkpoint, indent=2), encoding="utf-8"
        )

    metric_rows = []
    retained = []
    for scenario in SCENARIOS:
        for episode_index in range(experiment.episodes):
            seed = experiment.evaluation_seed + episode_index
            for model in RL_MODELS:
                trajectory = simulate_rl_episode(
                    model, scenario, seed, policies, config, regimes
                )
                metric_rows.extend(summarize_rl_episode(trajectory, config, regimes))
                if episode_index == 0:
                    retained.append(trajectory)
    trajectories = pd.concat(retained, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    aggregate = aggregate_rl_metrics(metrics)
    paired = paired_rl_comparisons(metrics, experiment.evaluation_seed)

    training_history.to_csv(output / "training_curves.csv", index=False)
    trajectories.to_csv(output / "representative_trajectories.csv", index=False)
    metrics.to_csv(output / "episode_switch_metrics.csv", index=False)
    aggregate.to_csv(output / "aggregate_metrics.csv", index=False)
    paired.to_csv(output / "adex_vs_hmm_paired.csv", index=False)
    metadata = {
        "cartpole_config": asdict(config),
        "experiment_config": asdict(experiment),
        "regimes": [asdict(regime) for regime in regimes],
        "policies": {key: value.tolist() for key, value in policies.items()},
        "training_evaluation_seeds_disjoint": True,
        "causal_filtering": True,
    }
    (output / "experiment.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    save_rl_figures(output, trajectories, aggregate, training_history, config)
    _write_rl_summary(output, aggregate, paired, policies, experiment)
    print("\nTransition-shift RL benchmark")
    print(aggregate.to_string(index=False))
    print(f"\nResults written to {output}")
