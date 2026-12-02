"""Expert-free continual adaptation on DMC CartPole rail friction shifts."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_are

from .continual_arbitration import (
    AdExTTTGate,
    CUSUMChangeDetector,
    DynamicBayesianArbitrator,
    PageHinkleyChangeDetector,
    TwoTimescaleAdapter,
)
from .dmc_transition import (
    DMCRegime,
    build_dmc_model,
    dmc_balance_reward,
    dmc_policy_action,
    dmc_step,
    initial_dmc_state,
    set_data_state,
    state_from_data,
)


@dataclass(frozen=True)
class ContinualFrictionConfig:
    horizon_steps: int = 1000
    switch_steps: tuple[int, ...] = (200, 400, 650, 825)
    regime_sequence: tuple[int, ...] = (0, 1, 2, 1, 0)
    episodes: int = 32
    evaluation_seed: int = 12100
    gate_validation_seed: int = 11100
    gate_validation_episodes: int = 8
    external_force_std_n: float = 0.10
    transition_scale: tuple[float, ...] = (4e-5, 0.006, 4e-5, 0.010)
    threshold_surprise: float = 2.0
    failure_angle_deg: float = 12.0
    failure_position_m: float = 1.75
    replay_size: int = 40
    adex_threshold: float = 1.0
    adex_spike_increment: float = 4.0
    adex_tau_adaptation_steps: float = 100.0
    adex_recovery_duration_steps: int = 12
    cusum_reference_value: float = 0.30
    cusum_threshold: float = 8.0
    page_hinkley_delta: float = 0.05
    page_hinkley_threshold: float = 6.0


FRICTION_REGIMES = (
    DMCRegime("nominal", 1.0, 0.10, 1.0, 10.0),
    DMCRegime(
        "mild_friction",
        1.0,
        0.10,
        1.0,
        10.0,
        slider_frictionloss_n=0.45,
        slider_damping_ns_m=0.015,
    ),
    DMCRegime(
        "high_friction",
        1.0,
        0.10,
        1.0,
        10.0,
        slider_frictionloss_n=2.0,
        slider_damping_ns_m=0.08,
    ),
)

CONTROLLERS = (
    "Frozen",
    "Always-TTT",
    "Threshold-TTT",
    "CUSUM-TTT",
    "Page-Hinkley-TTT",
    "AdEx-TTT",
    "Bayes-TTT",
    "AdEx+Bayes-TTT",
)


def friction_schedule(config: ContinualFrictionConfig) -> np.ndarray:
    schedule = np.full(config.horizon_steps, config.regime_sequence[0], dtype=int)
    for step, regime_index in zip(config.switch_steps, config.regime_sequence[1:]):
        schedule[step:] = regime_index
    return schedule


def _finite_difference_linearization(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    state0 = np.zeros(4)
    epsilon = 1e-5

    def transition(state: np.ndarray, action: float) -> np.ndarray:
        data = mujoco.MjData(model)
        set_data_state(model, data, state)
        return dmc_step(model, data, action)

    a = np.empty((4, 4))
    for column in range(4):
        offset = np.zeros(4)
        offset[column] = epsilon
        a[:, column] = (
            transition(state0 + offset, 0.0) - transition(state0 - offset, 0.0)
        ) / (2.0 * epsilon)
    b = (
        (transition(state0, epsilon) - transition(state0, -epsilon))
        / (2.0 * epsilon)
    ).reshape(4, 1)
    return a, b


def _lqr_gain(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    q = np.diag([0.35, 0.08, 18.0, 1.2])
    r = np.array([[0.12]])
    p = solve_discrete_are(a, b, q, r)
    gain = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a).reshape(-1)
    if not np.all(np.isfinite(gain)) or np.max(np.abs(gain)) > 100.0:
        raise ValueError("unsafe online LQR gain")
    return gain


class ResidualDynamicsTTT:
    """Small RLS residual adapter trained from recent test transitions."""

    def __init__(self, nominal_model: mujoco.MjModel, replay_size: int = 40) -> None:
        self.nominal_model = nominal_model
        self.prediction_data = mujoco.MjData(nominal_model)
        self.nominal_a, self.nominal_b = _finite_difference_linearization(nominal_model)
        self.nominal_gain = _lqr_gain(self.nominal_a, self.nominal_b)
        self.current_gain = self.nominal_gain.copy()
        # residual = W @ [state(4), action, bias]
        self.weights = np.zeros((4, 6))
        self.covariance = np.eye(6) * 25.0
        self.replay: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=replay_size)
        self.replay_cursor = 0

    def nominal_prediction(self, state: np.ndarray, action: float) -> np.ndarray:
        set_data_state(self.nominal_model, self.prediction_data, state)
        return dmc_step(self.nominal_model, self.prediction_data, action)

    @staticmethod
    def features(state: np.ndarray, action: float) -> np.ndarray:
        return np.concatenate([np.asarray(state, dtype=float), [float(action), 1.0]])

    def prediction(self, state: np.ndarray, action: float) -> np.ndarray:
        feature = self.features(state, action)
        return self.nominal_prediction(state, action) + self.weights @ feature

    def remember(
        self, state: np.ndarray, action: float, next_state: np.ndarray
    ) -> None:
        feature = self.features(state, action)
        target = np.asarray(next_state) - self.nominal_prediction(state, action)
        self.replay.append((feature, target))

    def update(self, steps: int) -> int:
        if not self.replay or steps <= 0:
            return 0
        for _ in range(steps):
            index = self.replay_cursor % len(self.replay)
            feature, target = self.replay[index]
            self.replay_cursor += 1
            covariance_feature = self.covariance @ feature
            denominator = 0.995 + float(feature @ covariance_feature)
            gain = covariance_feature / max(denominator, 1e-9)
            error = target - self.weights @ feature
            self.weights += np.outer(error, gain)
            self.covariance = (
                self.covariance - np.outer(gain, feature) @ self.covariance
            ) / 0.995
            # Anchor the tiny adapter and prevent a single noisy transition
            # from producing an unsafe recovery controller.
            self.weights *= 0.9995
            self.weights[:, :5] = np.clip(self.weights[:, :5], -0.45, 0.45)
            self.weights[:, 5] = np.clip(self.weights[:, 5], -0.08, 0.08)
        self._refresh_gain()
        return int(steps)

    def _refresh_gain(self) -> None:
        candidate_a = self.nominal_a + self.weights[:, :4]
        candidate_b = self.nominal_b + self.weights[:, 4:5]
        try:
            candidate = _lqr_gain(candidate_a, candidate_b)
        except (ValueError, np.linalg.LinAlgError):
            return
        # Smooth gain changes because the adapter is deliberately tiny and
        # receives noisy one-step targets.
        self.current_gain = 0.8 * self.current_gain + 0.2 * candidate

    def recovery_action(self, base_action: float, state: np.ndarray) -> float:
        correction = -float((self.current_gain - self.nominal_gain) @ state)
        return float(np.clip(base_action + 0.7 * correction, -1.0, 1.0))


def _load_nominal_policy(root: Path) -> np.ndarray:
    checkpoint = root / "results_dmc_transition" / "policy_checkpoint.json"
    if not checkpoint.exists():
        raise FileNotFoundError(
            "Run run_dmc_transition.py once or provide its nominal policy checkpoint"
        )
    content = json.loads(checkpoint.read_text(encoding="utf-8"))
    return np.asarray(content["policies"]["expert_0"], dtype=float)


def _normalized_error(
    observed: np.ndarray, predicted: np.ndarray, config: ContinualFrictionConfig
) -> float:
    residual = (np.asarray(observed) - np.asarray(predicted)) / np.asarray(
        config.transition_scale
    )
    return float(np.sqrt(np.mean(residual**2)))


def _failure_risk(state: np.ndarray, config: ContinualFrictionConfig) -> float:
    angle_ratio = abs(np.rad2deg(state[2])) / config.failure_angle_deg
    position_ratio = abs(state[0]) / config.failure_position_m
    return float(np.clip(max(angle_ratio, position_ratio) ** 2, 0.0, 1.0))


def _friction_gate(config: ContinualFrictionConfig) -> AdExTTTGate:
    return AdExTTTGate(
        threshold=config.adex_threshold,
        spike_increment=config.adex_spike_increment,
        tau_adaptation_steps=config.adex_tau_adaptation_steps,
        recovery_duration_steps=config.adex_recovery_duration_steps,
    )


@dataclass
class _MatchedBurstScheduler:
    """Give every non-AdEx detector the same burst and recovery budget."""

    recovery_duration_steps: int = 12
    spike_update_steps: int = 8
    active_update_steps: int = 1
    remaining: int = 0

    def step(self, detector_event: bool) -> tuple[bool, bool, int]:
        new_event = bool(detector_event and self.remaining == 0)
        if new_event:
            self.remaining = self.recovery_duration_steps
        active = self.remaining > 0
        updates = self.spike_update_steps if new_event else self.active_update_steps * int(active)
        self.remaining = max(0, self.remaining - 1)
        return new_event, active, updates


def simulate_friction_episode(
    controller: str,
    episode_seed: int,
    nominal_policy: np.ndarray,
    config: ContinualFrictionConfig = ContinualFrictionConfig(),
) -> pd.DataFrame:
    if controller not in CONTROLLERS:
        raise ValueError(controller)
    models = [build_dmc_model(regime) for regime in FRICTION_REGIMES]
    schedule = friction_schedule(config)
    rng = np.random.default_rng(episode_seed + 70000)
    force_noise = rng.normal(0.0, config.external_force_std_n, config.horizon_steps)
    state = initial_dmc_state(episode_seed)
    current_regime = int(schedule[0])
    actual_data = mujoco.MjData(models[current_regime])
    set_data_state(models[current_regime], actual_data, state)

    learner = ResidualDynamicsTTT(models[0], config.replay_size)
    adex_gate = _friction_gate(config)
    cusum = CUSUMChangeDetector(
        reference_value=config.cusum_reference_value,
        threshold=config.cusum_threshold,
    )
    page_hinkley = PageHinkleyChangeDetector(
        delta=config.page_hinkley_delta,
        threshold=config.page_hinkley_threshold,
    )
    matched_scheduler = _MatchedBurstScheduler(
        recovery_duration_steps=config.adex_recovery_duration_steps
    )
    bayes = DynamicBayesianArbitrator.for_recovery_control()
    combined = TwoTimescaleAdapter(
        gate=_friction_gate(config),
        arbitrator=DynamicBayesianArbitrator.for_recovery_control(),
    )
    fast_active = False
    total_updates = 0
    records = []

    for step in range(config.horizon_steps):
        regime_index = int(schedule[step])
        if regime_index != current_regime:
            old_time = float(actual_data.time)
            current_regime = regime_index
            actual_data = mujoco.MjData(models[current_regime])
            set_data_state(models[current_regime], actual_data, state, old_time)

        base_action = dmc_policy_action(nominal_policy, state)
        recovery_action = learner.recovery_action(base_action, state)
        if controller == "Frozen":
            control_weight = 0.0
        elif controller == "Always-TTT":
            control_weight = 1.0
        elif controller in (
            "Threshold-TTT",
            "CUSUM-TTT",
            "Page-Hinkley-TTT",
            "AdEx-TTT",
        ):
            control_weight = 0.75 if fast_active else 0.0
        elif controller == "Bayes-TTT":
            control_weight = bayes.adapted_probability
        else:
            control_weight = combined.adapted_control_weight
        action = float(
            np.clip(
                (1.0 - control_weight) * base_action
                + control_weight * recovery_action,
                -1.0,
                1.0,
            )
        )

        base_prediction = learner.nominal_prediction(state, action)
        adapted_prediction = learner.prediction(state, action)
        next_state = dmc_step(
            models[current_regime], actual_data, action, float(force_noise[step])
        )
        base_error = _normalized_error(next_state, base_prediction, config)
        adapted_error = _normalized_error(next_state, adapted_prediction, config)
        risk = _failure_risk(next_state, config)
        learner.remember(state, action, next_state)

        spike = False
        updates = 0
        if controller == "Always-TTT":
            updates = 1
        elif controller in ("Threshold-TTT", "CUSUM-TTT", "Page-Hinkley-TTT"):
            if controller == "Threshold-TTT":
                detector_event = adapted_error > config.threshold_surprise
            elif controller == "CUSUM-TTT":
                detector_event = cusum.step(adapted_error)
            else:
                detector_event = page_hinkley.step(adapted_error)
            spike, fast_active, updates = matched_scheduler.step(
                detector_event or risk >= 1.0
            )
        elif controller == "AdEx-TTT":
            gate_state = adex_gate.step(adapted_error, risk)
            spike = gate_state.spike
            fast_active = gate_state.recovery_active
            updates = 8 if spike else int(fast_active)
        elif controller == "Bayes-TTT":
            bayes.update(base_error, adapted_error)
            updates = 1
        elif controller == "AdEx+Bayes-TTT":
            decision = combined.observe(base_error, adapted_error, adapted_error, risk)
            spike = decision.adex_spike
            fast_active = decision.recovery_active
            updates = decision.ttt_updates
        updates = learner.update(updates)
        total_updates += updates

        unsafe = bool(
            abs(np.rad2deg(next_state[2])) > config.failure_angle_deg
            or abs(next_state[0]) > config.failure_position_m
        )
        records.append(
            {
                "controller": controller,
                "episode_seed": episode_seed,
                "step": step,
                "time_s": step * float(models[0].opt.timestep),
                "regime_index": regime_index,
                "regime_name": FRICTION_REGIMES[regime_index].name,
                "position_m": float(next_state[0]),
                "angle_deg": float(np.rad2deg(next_state[2])),
                "action": action,
                "reward": dmc_balance_reward(next_state, action),
                "unsafe": unsafe,
                "base_prediction_error": base_error,
                "adapted_prediction_error": adapted_error,
                "failure_risk": risk,
                "adex_spike": spike,
                "recovery_active": fast_active,
                "adapted_control_weight": control_weight,
                "ttt_updates": updates,
                "cumulative_ttt_updates": total_updates,
            }
        )
        state = next_state
    return pd.DataFrame(records)


def _segment_metrics(
    trajectory: pd.DataFrame, config: ContinualFrictionConfig
) -> list[dict[str, float | int | str]]:
    boundaries = (0, *config.switch_steps, config.horizon_steps)
    rows = []
    for segment, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        frame = trajectory.iloc[start:stop]
        trigger_indices = np.flatnonzero(frame["adex_spike"].to_numpy(bool))
        rows.append(
            {
                "controller": str(frame["controller"].iloc[0]),
                "episode_seed": int(frame["episode_seed"].iloc[0]),
                "segment": segment,
                "regime_name": str(frame["regime_name"].iloc[0]),
                "mean_reward": float(frame["reward"].mean()),
                "angle_rmse_deg": float(np.sqrt(np.mean(frame["angle_deg"] ** 2))),
                "unsafe_rate": float(frame["unsafe"].mean()),
                "segment_failure": float(frame["unsafe"].any()),
                "mean_base_prediction_error": float(
                    frame["base_prediction_error"].mean()
                ),
                "mean_adapted_prediction_error": float(
                    frame["adapted_prediction_error"].mean()
                ),
                "ttt_updates": int(frame["ttt_updates"].sum()),
                "trigger_events": int(frame["adex_spike"].sum()),
                "triggered": float(len(trigger_indices) > 0),
                "recovery_delay_steps": (
                    float(trigger_indices[0]) if len(trigger_indices) else np.nan
                ),
            }
        )
    return rows


def paired_detector_comparisons(
    metrics: pd.DataFrame,
    bootstrap_samples: int = 10000,
    seed: int = 1729,
) -> pd.DataFrame:
    """Paired holdout comparison; positive values favor AdEx-TTT."""
    rng = np.random.default_rng(seed)
    rows = []
    baselines = ("Threshold-TTT", "CUSUM-TTT", "Page-Hinkley-TTT")
    measured = (
        "recovery_delay_steps",
        "ttt_updates",
        "mean_adapted_prediction_error",
        "angle_rmse_deg",
    )
    for segment in (1, 2):
        selected = metrics.loc[metrics["segment"] == segment]
        for baseline in baselines:
            for metric in measured:
                pivot = selected.loc[
                    selected["controller"].isin((baseline, "AdEx-TTT"))
                ].pivot(index="episode_seed", columns="controller", values=metric)
                pivot = pivot.dropna()
                if pivot.empty or baseline not in pivot or "AdEx-TTT" not in pivot:
                    continue
                differences = (
                    pivot[baseline].to_numpy() - pivot["AdEx-TTT"].to_numpy()
                )
                samples = rng.choice(
                    differences,
                    size=(bootstrap_samples, len(differences)),
                    replace=True,
                ).mean(axis=1)
                rows.append(
                    {
                        "segment": segment,
                        "regime_name": str(selected["regime_name"].iloc[0]),
                        "baseline": baseline,
                        "metric": metric,
                        "n_pairs": len(differences),
                        "mean_improvement": float(differences.mean()),
                        "ci_low": float(np.quantile(samples, 0.025)),
                        "ci_high": float(np.quantile(samples, 0.975)),
                        "probability_positive": float(np.mean(samples > 0.0)),
                    }
                )
    return pd.DataFrame(rows)


def run_continual_friction(
    root: Path,
    config: ContinualFrictionConfig = ContinualFrictionConfig(),
) -> None:
    output = root / "results_dmc_continual_friction"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    policy = _load_nominal_policy(root)
    retained = []
    metric_rows = []
    for episode_index in range(config.episodes):
        seed = config.evaluation_seed + episode_index
        for controller in CONTROLLERS:
            trajectory = simulate_friction_episode(controller, seed, policy, config)
            metric_rows.extend(_segment_metrics(trajectory, config))
            if episode_index == 0:
                retained.append(trajectory)
    trajectories = pd.concat(retained, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    aggregate = (
        metrics.groupby(["controller", "segment", "regime_name"], sort=False)
        .agg(
            mean_reward=("mean_reward", "mean"),
            angle_rmse_deg=("angle_rmse_deg", "mean"),
            failure_rate=("segment_failure", "mean"),
            unsafe_rate=("unsafe_rate", "mean"),
            base_prediction_error=("mean_base_prediction_error", "mean"),
            adapted_prediction_error=("mean_adapted_prediction_error", "mean"),
            ttt_updates=("ttt_updates", "mean"),
            trigger_events=("trigger_events", "mean"),
            trigger_rate=("triggered", "mean"),
            recovery_delay_steps=("recovery_delay_steps", "mean"),
        )
        .reset_index()
    )
    paired = paired_detector_comparisons(metrics)
    trajectories.to_csv(output / "representative_trajectories.csv", index=False)
    metrics.to_csv(output / "episode_segment_metrics.csv", index=False)
    aggregate.to_csv(output / "aggregate_metrics.csv", index=False)
    paired.to_csv(output / "detector_paired_comparisons.csv", index=False)
    (output / "experiment.json").write_text(
        json.dumps(
            {
                "config": asdict(config),
                "regimes": [asdict(regime) for regime in FRICTION_REGIMES],
                "controllers": CONTROLLERS,
                "expert_free": True,
                "causal_updates": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _save_figure(trajectories, config, figures / "friction_adaptation.png")
    _write_summary(output, aggregate, config)
    print(aggregate.to_string(index=False))
    print(f"\nResults written to {output}")


def _save_figure(
    trajectories: pd.DataFrame,
    config: ContinualFrictionConfig,
    output: Path,
) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    for controller in CONTROLLERS:
        frame = trajectories.loc[trajectories["controller"] == controller]
        axes[0].plot(frame["time_s"], frame["angle_deg"], label=controller)
        axes[1].plot(frame["time_s"], frame["base_prediction_error"])
        axes[2].plot(frame["time_s"], frame["adapted_control_weight"])
        axes[3].plot(frame["time_s"], frame["cumulative_ttt_updates"])
    for axis in axes:
        for switch in config.switch_steps:
            axis.axvline(switch * 0.01, color="black", linewidth=0.7, alpha=0.5)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("angle (deg)")
    axes[1].set_ylabel("base SPE")
    axes[2].set_ylabel("recovery weight")
    axes[3].set_ylabel("TTT updates")
    axes[3].set_xlabel("time (s)")
    axes[0].legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _write_summary(
    output: Path,
    aggregate: pd.DataFrame,
    config: ContinualFrictionConfig,
) -> None:
    def result(controller: str, segment: int, metric: str) -> float:
        selected = aggregate.loc[
            (aggregate["controller"] == controller)
            & (aggregate["segment"] == segment),
            metric,
        ]
        return float(selected.iloc[0])

    adex_high_delay = result("AdEx-TTT", 2, "recovery_delay_steps")
    threshold_high_delay = result("Threshold-TTT", 2, "recovery_delay_steps")
    adex_high_updates = result("AdEx-TTT", 2, "ttt_updates")
    threshold_high_updates = result("Threshold-TTT", 2, "ttt_updates")
    cusum_high_updates = result("CUSUM-TTT", 2, "ttt_updates")
    page_hinkley_high_updates = result("Page-Hinkley-TTT", 2, "ttt_updates")
    always_high_updates = result("Always-TTT", 2, "ttt_updates")
    adex_mild_trigger = result("AdEx-TTT", 1, "trigger_rate")
    threshold_mild_trigger = result("Threshold-TTT", 1, "trigger_rate")
    maximum_failure = float(aggregate["failure_rate"].max())
    lines = [
        "# Expert-free DMC CartPole friction adaptation",
        "",
        "Frozen nominal policy와 하나의 online residual dynamics adapter만 사용합니다. "
        "regime label과 regime별 expert는 controller에 제공되지 않습니다. 모든 update는 "
        "transition을 관측한 다음 수행되어 다음 action부터 적용됩니다.",
        "",
        f"Holdout seeds: {config.evaluation_seed}--"
        f"{config.evaluation_seed + config.episodes - 1}",
        f"AdEx gate validation seeds: {config.gate_validation_seed}--"
        f"{config.gate_validation_seed + config.gate_validation_episodes - 1}",
        "",
        "## 핵심 결과",
        "",
        f"- mild friction trigger rate는 AdEx-TTT {adex_mild_trigger:.0%}, "
        f"fixed-threshold TTT {threshold_mild_trigger:.0%}였습니다.",
        f"- high friction trigger delay는 AdEx-TTT {adex_high_delay:.1f} step, "
        f"threshold-TTT {threshold_high_delay:.1f} step이었습니다.",
        f"- high friction update 수는 AdEx-TTT {adex_high_updates:.1f}, "
        f"threshold-TTT {threshold_high_updates:.1f}, always-TTT "
        f"{always_high_updates:.1f}회였습니다.",
        f"- 고전적 sequential baseline의 high-friction update 수는 CUSUM-TTT "
        f"{cusum_high_updates:.1f}, Page-Hinkley-TTT "
        f"{page_hinkley_high_updates:.1f}회였습니다. 따라서 AdEx의 우위 여부는 "
        "latency뿐 아니라 adapted SPE와 update budget을 함께 보고 판단해야 합니다.",
        f"- 모든 조건의 최대 failure rate는 {maximum_failure:.0%}였습니다. 따라서 "
        "이 friction-only 결과는 failure prevention이 아니라 fast/sparse transition "
        "adaptation 근거로만 해석해야 합니다.",
        "",
        "| Controller | Segment | Regime | Reward | Angle RMSE | Failure | Base SPE | Adapted SPE | Updates | Trigger | Delay |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate.itertuples(index=False):
        delay = "-" if not np.isfinite(row.recovery_delay_steps) else f"{row.recovery_delay_steps:.1f}"
        lines.append(
            f"| {row.controller} | {row.segment} | {row.regime_name} | "
            f"{row.mean_reward:.3f} | {row.angle_rmse_deg:.3f} | "
            f"{row.failure_rate:.3f} | {row.base_prediction_error:.2f} | "
            f"{row.adapted_prediction_error:.2f} | {row.ttt_updates:.1f} | "
            f"{row.trigger_rate:.2f} | {delay} |"
        )
    lines.extend(
        [
            "",
            "이 첫 구현은 linear residual system identification + LQR correction을 쓰는 "
            "구조 검증입니다. 최종 multi-task 결과에서는 동일 actor/adapter architecture와 "
            "matched update budget을 사용해야 합니다.",
        ]
    )
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
