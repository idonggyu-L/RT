"""Four-task DMC benchmark for expert-free transition adaptation.

Every task uses one frozen nominal controller and one small online residual
model. Regime labels are never exposed to the controller.
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd
from dm_control import suite

from .continual_arbitration import (
    AdExTTTGate,
    CUSUMChangeDetector,
    DynamicBayesianArbitrator,
    PageHinkleyChangeDetector,
    TwoTimescaleAdapter,
)
from .dmc_transition import dmc_policy_action


@dataclass(frozen=True)
class FourTaskConfig:
    horizon_steps: int = 750
    switch_steps: tuple[int, ...] = (150, 300, 450, 600)
    episodes: int = 12
    evaluation_seed: int = 14100
    success_reward: float = 0.80
    recovery_window_steps: int = 15
    threshold_surprise: float = 2.0
    replay_size: int = 48
    spike_updates: int = 8
    recovery_duration_steps: int = 12


@dataclass(frozen=True)
class TaskSpec:
    key: str
    domain: str
    task: str
    state_scale: tuple[float, ...]
    error_scale: tuple[float, ...]


TASKS = (
    TaskSpec("cartpole_balance", "cartpole", "balance", (1, 3.2, 2, 8), (2e-4, 2e-4, 8e-3, 1.5e-2)),
    TaskSpec("point_mass_easy", "point_mass", "easy", (.3, .3, 1, 1), (4e-5, 4e-5, 1.5e-3, 1.5e-3)),
    TaskSpec("reacher_easy", "reacher", "easy", (3.2, 3.2, 5, 5), (5e-4, 5e-4, 2e-2, 2e-2)),
    TaskSpec("reacher_hard", "reacher", "hard", (3.2, 3.2, 5, 5), (5e-4, 5e-4, 2e-2, 2e-2)),
)

REGIME_NAMES = ("nominal", "mass_damping", "gain_loss", "reverse_delay", "nominal_return")
CONTROLLERS = (
    "Frozen", "Always-TTT", "Threshold-TTT", "CUSUM-TTT",
    "Page-Hinkley-TTT", "AdEx-TTT", "Bayes-TTT", "AdEx+Bayes-TTT",
)


def regime_schedule(config: FourTaskConfig) -> np.ndarray:
    schedule = np.zeros(config.horizon_steps, dtype=int)
    for index, switch in enumerate(config.switch_steps, start=1):
        schedule[switch:] = index
    return schedule


def _nominal_parameters(physics) -> dict[str, np.ndarray]:
    model = physics.model.ptr
    return {name: getattr(model, name).copy() for name in (
        "body_mass", "body_inertia", "dof_damping", "actuator_gear"
    )}


def _apply_regime(physics, nominal: dict[str, np.ndarray], regime: int) -> int:
    model, data = physics.model.ptr, physics.data.ptr
    # mj_setConst evaluates constants at qpos0, so preserve the live episode
    # state explicitly across an in-place parameter change.
    live_state = np.asarray(physics.get_state()).copy()
    mass, damping, gain, delay = {
        0: (1.0, 1.0, 1.0, 0), 1: (1.6, 4.0, .75, 0),
        2: (1.0, 1.0, .25, 0), 3: (1.0, 1.0, -.70, 2),
        4: (1.0, 1.0, 1.0, 0),
    }[int(regime)]
    model.body_mass[:] = nominal["body_mass"] * mass
    model.body_inertia[:] = nominal["body_inertia"] * mass
    model.dof_damping[:] = nominal["dof_damping"] * damping
    model.actuator_gear[:] = nominal["actuator_gear"] * gain
    mujoco.mj_setConst(model, data)
    physics.set_state(live_state)
    mujoco.mj_forward(model, data)
    return delay


def _cartpole_policy(root: Path) -> np.ndarray:
    checkpoint = root / "results_dmc_transition" / "policy_checkpoint.json"
    content = json.loads(checkpoint.read_text(encoding="utf-8"))
    return np.asarray(content["policies"]["expert_0"], dtype=float)


class NominalController:
    def __init__(self, spec: TaskSpec, root: Path) -> None:
        self.spec = spec
        self.cartpole_weights = _cartpole_policy(root) if spec.domain == "cartpole" else None

    def action(self, physics) -> np.ndarray:
        if self.spec.domain == "cartpole":
            q, v = np.asarray(physics.data.qpos), np.asarray(physics.data.qvel)
            return np.array([dmc_policy_action(self.cartpole_weights, np.array([q[0], v[0], q[1], v[1]]))])
        if self.spec.domain == "point_mass":
            return np.clip(-20 * np.asarray(physics.data.qpos) - 2 * np.asarray(physics.data.qvel), -1, 1)
        if self.spec.domain == "reacher":
            model, data = physics.model.ptr, physics.data.ptr
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "finger")
            bid = int(model.geom_bodyid[gid])
            jac, rot = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mujoco.mj_jac(model, data, jac, rot, data.geom_xpos[gid], bid)
            target = np.asarray(physics.named.data.geom_xpos["target"][:2])
            finger = np.asarray(physics.named.data.geom_xpos["finger"][:2])
            torque = jac[:2].T @ (5 * (target - finger)) - .02 * np.asarray(physics.data.qvel)
            return np.clip(torque / .05, -1, 1)
        raise ValueError(self.spec.key)


class ResidualActionAdapter:
    """RLS residual model plus local inverse-dynamics correction."""

    def __init__(self, physics, state_scale, action_size: int, replay_size: int) -> None:
        self.physics = physics
        self.state_scale = np.asarray(state_scale, dtype=float)
        self.state_size = len(self.state_scale)
        self.action_size = action_size
        self.feature_size = self.state_size + action_size + 1
        self.weights = np.zeros((self.state_size, self.feature_size))
        self.covariance = np.eye(self.feature_size) * 20
        self.replay = deque(maxlen=replay_size)
        self.cursor = 0
        self.external_force = np.zeros(self.state_size // 2)

    def _step(self, state, action) -> np.ndarray:
        # Reused finite-difference buffers retain solver warm-start state.
        # Resetting the buffer makes every prediction a pure f(s, a) query.
        mujoco.mj_resetData(self.physics.model.ptr, self.physics.data.ptr)
        self.physics.set_state(np.asarray(state))
        self.physics.set_control(np.asarray(action))
        self.physics.data.qfrc_applied[:] = self.external_force
        mujoco.mj_forward(self.physics.model.ptr, self.physics.data.ptr)
        self.physics.step()
        return np.asarray(self.physics.get_state()).copy()

    def nominal_prediction(self, state, action) -> np.ndarray:
        return self._step(state, action)

    def features(self, state, action) -> np.ndarray:
        return np.concatenate([np.tanh(np.asarray(state) / self.state_scale), np.asarray(action), [1.]])

    def prediction(self, state, action) -> np.ndarray:
        return self.nominal_prediction(state, action) + self.weights @ self.features(state, action)

    def remember(self, state, action, next_state) -> None:
        target = np.asarray(next_state) - self.nominal_prediction(state, action)
        self.replay.append((self.features(state, action), target))

    def update(self, count: int) -> int:
        if count <= 0 or not self.replay:
            return 0
        recent_count = min(len(self.replay), max(1, count))
        for index in range(count):
            # TTT is failure-triggered: consume the newest transitions first
            # instead of spending the critical burst on stale nominal replay.
            feature, target = self.replay[-1 - (index % recent_count)]
            self.cursor += 1
            cf = self.covariance @ feature
            gain = cf / max(.99 + feature @ cf, 1e-9)
            self.weights += np.outer(target - self.weights @ feature, gain)
            self.covariance = (self.covariance - np.outer(gain, feature) @ self.covariance) / .99
            self.weights *= .999
        self.weights = np.clip(self.weights, -2, 2)
        return count

    def recovery_action(self, state, base_action) -> np.ndarray:
        epsilon = .05
        columns = []
        for index in range(self.action_size):
            offset = np.zeros(self.action_size); offset[index] = epsilon
            columns.append((self.nominal_prediction(state, offset) - self.nominal_prediction(state, -offset)) / (2 * epsilon))
        nominal_b = np.column_stack(columns)
        residual_b = self.weights[:, self.state_size:self.state_size + self.action_size]
        drift = self.weights @ self.features(state, np.zeros(self.action_size))
        try:
            action = np.linalg.lstsq(nominal_b + residual_b, nominal_b @ np.asarray(base_action) - drift, rcond=1e-4)[0]
        except np.linalg.LinAlgError:
            action = np.asarray(base_action)
        if not np.all(np.isfinite(action)):
            action = np.asarray(base_action)
        return np.clip(action, -1, 1)


@dataclass
class BurstScheduler:
    remaining: int = 0
    duration: int = 12
    spike_updates: int = 8

    def step(self, event: bool) -> tuple[bool, bool, int]:
        new = bool(event and self.remaining == 0)
        if new:
            self.remaining = self.duration
        active = self.remaining > 0
        updates = self.spike_updates if new else int(active)
        self.remaining = max(0, self.remaining - 1)
        return new, active, updates


def _normalized_error(observed, predicted, spec: TaskSpec) -> float:
    residual = (np.asarray(observed) - np.asarray(predicted)) / np.asarray(spec.error_scale)
    return float(np.clip(np.sqrt(np.mean(residual ** 2)), 0, 50))


def simulate_episode(root: Path, spec: TaskSpec, controller: str, seed: int, config: FourTaskConfig) -> pd.DataFrame:
    env = suite.load(spec.domain, spec.task, task_kwargs={"random": seed})
    env.reset()
    nominal = _nominal_parameters(env.physics)
    learner = ResidualActionAdapter(env.physics.copy(share_model=False), spec.state_scale, int(np.prod(env.action_spec().shape)), config.replay_size)
    policy = NominalController(spec, root)
    gate = AdExTTTGate(spike_increment=4, tau_adaptation_steps=100, recovery_duration_steps=config.recovery_duration_steps)
    cusum, page = CUSUMChangeDetector(.3, 8), PageHinkleyChangeDetector(.05, 6)
    burst = BurstScheduler(duration=config.recovery_duration_steps, spike_updates=config.spike_updates)
    bayes = DynamicBayesianArbitrator.for_recovery_control()
    combined = TwoTimescaleAdapter(
        gate=AdExTTTGate(spike_increment=4, tau_adaptation_steps=100, recovery_duration_steps=config.recovery_duration_steps),
        arbitrator=DynamicBayesianArbitrator.for_recovery_control(),
    )
    schedule = regime_schedule(config)
    current, fast_active, total_updates = -1, False, 0
    delay_queue, action_delay = deque(), 0
    records = []
    for step in range(config.horizon_steps):
        regime = int(schedule[step])
        if regime != current:
            current = regime
            action_delay = _apply_regime(env.physics, nominal, regime)
            delay_queue = deque([np.zeros(learner.action_size) for _ in range(action_delay)], maxlen=action_delay + 1)
        state = np.asarray(env.physics.get_state()).copy()
        if spec.domain == "point_mass":
            external_force = .12 * np.array([np.sin(.11 * step), np.cos(.13 * step)])
        else:
            external_force = np.zeros(env.physics.model.ptr.nv)
        learner.external_force = external_force
        env.physics.data.qfrc_applied[:] = external_force
        base_action = policy.action(env.physics)
        recovery_action = learner.recovery_action(state, base_action)
        if controller == "Frozen": weight = 0.
        elif controller == "Always-TTT": weight = 1.
        elif controller in ("Threshold-TTT", "CUSUM-TTT", "Page-Hinkley-TTT", "AdEx-TTT"): weight = .85 if fast_active else 0.
        elif controller == "Bayes-TTT": weight = bayes.adapted_probability
        else: weight = combined.adapted_control_weight
        command = np.clip((1 - weight) * base_action + weight * recovery_action, -1, 1)
        if action_delay:
            delay_queue.append(command.copy()); applied = delay_queue.popleft()
        else:
            applied = command
        base_prediction = learner.nominal_prediction(state, command)
        adapted_prediction = learner.prediction(state, command)
        ts = env.step(applied)
        next_state = np.asarray(env.physics.get_state()).copy()
        reward = float(ts.reward or 0.)
        base_error = _normalized_error(next_state, base_prediction, spec)
        adapted_error = _normalized_error(next_state, adapted_prediction, spec)
        learner.remember(state, command, next_state)
        event, updates = False, 0
        if controller == "Always-TTT": updates = 1
        elif controller in ("Threshold-TTT", "CUSUM-TTT", "Page-Hinkley-TTT"):
            detected = adapted_error > config.threshold_surprise if controller == "Threshold-TTT" else (cusum.step(adapted_error) if controller == "CUSUM-TTT" else page.step(adapted_error))
            event, fast_active, updates = burst.step(detected)
        elif controller == "AdEx-TTT":
            # Reward can be low during normal target acquisition (especially
            # Reacher), so transition surprise alone drives change detection.
            state_gate = gate.step(min(adapted_error, 2.0), 0.0)
            event, fast_active = state_gate.spike, state_gate.recovery_active
            updates = config.spike_updates if event else int(fast_active)
        elif controller == "Bayes-TTT":
            previous = bayes.adapted_probability; bayes.update(base_error, adapted_error)
            event, updates = previous < .5 <= bayes.adapted_probability, 1
        elif controller == "AdEx+Bayes-TTT":
            decision = combined.observe(base_error, adapted_error, min(adapted_error, 2.0), 0.0)
            event, fast_active, updates = decision.adex_spike, decision.recovery_active, decision.ttt_updates
        updates = learner.update(updates); total_updates += updates
        records.append({
            "task": spec.key, "controller": controller, "episode_seed": seed,
            "step": step, "time_s": step * float(env.control_timestep()),
            "regime": regime, "regime_name": REGIME_NAMES[regime], "reward": reward,
            "success": reward >= config.success_reward, "base_prediction_error": base_error,
            "adapted_prediction_error": adapted_error, "detector_event": event,
            "adapted_control_weight": weight, "ttt_updates": updates,
            "cumulative_ttt_updates": total_updates, "action_norm": float(np.linalg.norm(command)),
            "state_0": float(next_state[0]), "state_1": float(next_state[1]),
            "state_2": float(next_state[2]), "state_3": float(next_state[3]),
        })
    return pd.DataFrame(records)


def _first_recovery(frame: pd.DataFrame, config: FourTaskConfig) -> float:
    rewards = frame["reward"].to_numpy(); window = config.recovery_window_steps
    rolling = np.convolve(rewards, np.ones(window) / window, mode="valid")
    failures = np.flatnonzero(rolling < config.success_reward)
    if not len(failures):
        return 0.0
    first_failure = int(failures[0])
    hits = np.flatnonzero(rolling[first_failure + 1:] >= config.success_reward)
    return float(first_failure + 1 + hits[0]) if len(hits) else float(len(frame))


def episode_metrics(trajectory: pd.DataFrame, config: FourTaskConfig, dt: float) -> list[dict]:
    boundaries = (0, *config.switch_steps, config.horizon_steps); rows = []
    for segment, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        frame = trajectory.iloc[start:stop]; events = np.flatnonzero(frame["detector_event"].to_numpy(bool))
        delay = float(events[0]) if len(events) else np.nan
        rows.append({
            "task": frame["task"].iloc[0], "controller": frame["controller"].iloc[0],
            "episode_seed": int(frame["episode_seed"].iloc[0]), "segment": segment,
            "regime_name": frame["regime_name"].iloc[0], "mean_reward": float(frame["reward"].mean()),
            "success_rate": float(frame["success"].mean()), "recognition_steps": delay,
            "recognition_time_s": delay * dt, "recovery_steps": _first_recovery(frame, config),
            "ttt_updates": int(frame["ttt_updates"].sum()),
            "mean_adapted_spe": float(frame["adapted_prediction_error"].mean()),
        })
    return rows


def _aggregate(metrics: pd.DataFrame) -> pd.DataFrame:
    shifted = metrics.loc[metrics["segment"].isin((1, 2, 3))]
    return shifted.groupby(["task", "controller"], sort=False).agg(
        mean_reward=("mean_reward", "mean"), success_rate=("success_rate", "mean"),
        detection_rate=("recognition_steps", lambda values: values.notna().mean()),
        recognition_steps=("recognition_steps", "mean"), recognition_time_s=("recognition_time_s", "mean"),
        recovery_steps=("recovery_steps", "mean"), ttt_updates_per_shift=("ttt_updates", "mean"),
        adapted_spe=("mean_adapted_spe", "mean"),
    ).reset_index()


def run_four_task_benchmark(root: Path, config: FourTaskConfig = FourTaskConfig()) -> None:
    output = root / "results_dmc_four_task"; figures = output / "figures"; figures.mkdir(parents=True, exist_ok=True)
    trajectories, metric_rows, runtimes = [], [], []
    for spec in TASKS:
        probe = suite.load(spec.domain, spec.task); dt = float(probe.control_timestep()); del probe
        for episode in range(config.episodes):
            for controller in CONTROLLERS:
                seed = config.evaluation_seed + episode; started = time.perf_counter()
                trajectory = simulate_episode(root, spec, controller, seed, config)
                runtimes.append({"task": spec.key, "controller": controller, "episode_seed": seed, "wall_time_s": time.perf_counter() - started})
                metric_rows.extend(episode_metrics(trajectory, config, dt))
                if episode == 0: trajectories.append(trajectory)
    trajectory_frame = pd.concat(trajectories, ignore_index=True); metrics = pd.DataFrame(metric_rows); aggregate = _aggregate(metrics)
    trajectory_frame.to_csv(output / "representative_trajectories.csv", index=False)
    metrics.to_csv(output / "episode_segment_metrics.csv", index=False)
    aggregate.to_csv(output / "four_task_tables.csv", index=False)
    pd.DataFrame(runtimes).to_csv(output / "runtime.csv", index=False)
    (output / "experiment.json").write_text(json.dumps({"config": asdict(config), "tasks": [asdict(x) for x in TASKS], "controllers": CONTROLLERS, "regimes": REGIME_NAMES, "expert_free": True, "causal_updates": True}, indent=2), encoding="utf-8")
    _save_figure(trajectory_frame, config, figures / "four_task_adaptation.png")
    _write_summary(output, aggregate, config)
    print(aggregate.to_string(index=False)); print(f"\nResults written to {output}")


def _save_figure(trajectories: pd.DataFrame, config: FourTaskConfig, path: Path) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(12, 11))
    for axis, spec in zip(axes, TASKS):
        selected = trajectories.loc[trajectories["task"] == spec.key]
        for controller in CONTROLLERS:
            frame = selected.loc[selected["controller"] == controller]
            axis.plot(frame["time_s"], frame["reward"], label=controller, alpha=.8)
        dt = float(selected["time_s"].iloc[1] - selected["time_s"].iloc[0])
        for switch in config.switch_steps: axis.axvline(switch * dt, color="black", lw=.7, alpha=.5)
        axis.set_title(spec.key.replace("_", " ")); axis.set_ylabel("reward"); axis.set_ylim(-.03, 1.03); axis.grid(alpha=.2)
    axes[-1].set_xlabel("environment time (s)"); axes[0].legend(ncol=4, fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def _write_summary(output: Path, aggregate: pd.DataFrame, config: FourTaskConfig) -> None:
    lines = ["# Four-task DMC transition adaptation", "", "Regime label과 regime별 expert 없이 causal online update만 사용했습니다.", "", f"Performance는 세 hidden-shift 구간 평균 DMC reward, Success는 reward >= {config.success_reward:.2f}, Recognition은 첫 detector event, Recovery는 {config.recovery_window_steps}-step rolling reward가 threshold로 복귀한 시점입니다.", ""]
    for spec in TASKS:
        lines += [f"## {spec.key}", "", "| Controller | Performance | Success | Detection | Recognition (step) | Recognition (s) | Recovery (step) | Updates/shift | Adapted SPE |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in aggregate.loc[aggregate["task"] == spec.key].itertuples(index=False):
            rs = "-" if not np.isfinite(row.recognition_steps) else f"{row.recognition_steps:.1f}"
            rt = "-" if not np.isfinite(row.recognition_time_s) else f"{row.recognition_time_s:.3f}"
            detection = "-" if row.controller in ("Frozen", "Always-TTT") else f"{row.detection_rate:.1%}"
            lines.append(f"| {row.controller} | {row.mean_reward:.3f} | {row.success_rate:.1%} | {detection} | {rs} | {rt} | {row.recovery_steps:.1f} | {row.ttt_updates_per_shift:.1f} | {row.adapted_spe:.3f} |")
        lines.append("")
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
