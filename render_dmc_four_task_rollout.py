"""Render actual MuJoCo frames for the four-task AdEx+Bayes rollout."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# macOS MuJoCo rendering must be initialized before dm_control is imported.
os.environ["MUJOCO_GL"] = "glfw"

import numpy as np
from PIL import Image, ImageDraw
from dm_control import suite


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from neuron_adaptation.dmc_four_task import (  # noqa: E402
    FourTaskConfig,
    REGIME_NAMES,
    TASKS,
    _apply_regime,
    _nominal_parameters,
    simulate_episode,
)


OUTPUT = ROOT / "results_dmc_four_task" / "four_task_policy_rollout.gif"
CONTROLLER = "AdEx+Bayes-TTT"
REGIME_COLORS = {
    "nominal": (76, 120, 168),
    "mass_damping": (245, 133, 24),
    "gain_loss": (178, 121, 162),
    "reverse_delay": (225, 87, 89),
    "nominal_return": (84, 162, 75),
}


def render(frame_stride: int = 10, fps: int = 10) -> Path:
    config = FourTaskConfig(episodes=1)
    seed = config.evaluation_seed
    trajectories = {
        spec.key: simulate_episode(ROOT, spec, CONTROLLER, seed, config)
        for spec in TASKS
    }
    environments = {}
    nominal_parameters = {}
    current_regimes = {}
    for spec in TASKS:
        env = suite.load(spec.domain, spec.task, task_kwargs={"random": seed})
        env.reset()
        environments[spec.key] = env
        nominal_parameters[spec.key] = _nominal_parameters(env.physics)
        current_regimes[spec.key] = -1

    indices = list(range(0, config.horizon_steps, frame_stride))
    if indices[-1] != config.horizon_steps - 1:
        indices.append(config.horizon_steps - 1)
    frames = []
    for step in indices:
        canvas = Image.new("RGB", (1040, 720), "white")
        draw = ImageDraw.Draw(canvas)
        reference = trajectories[TASKS[0].key].iloc[step]
        regime_name = str(reference["regime_name"])
        draw.rectangle((0, 0, 1040, 48), fill=REGIME_COLORS[regime_name])
        draw.text(
            (16, 16),
            f"Actual MuJoCo rollout | {CONTROLLER} | step {step}/749 | {regime_name}",
            fill="white",
        )
        for panel_index, spec in enumerate(TASKS):
            row_index, column_index = divmod(panel_index, 2)
            left = 10 + 515 * column_index
            top = 58 + 325 * row_index
            env = environments[spec.key]
            record = trajectories[spec.key].iloc[step]
            regime = int(record["regime"])
            if regime != current_regimes[spec.key]:
                _apply_regime(env.physics, nominal_parameters[spec.key], regime)
                current_regimes[spec.key] = regime
            state = record[["state_0", "state_1", "state_2", "state_3"]].to_numpy(float)
            env.physics.set_state(state)
            env.physics.forward()
            pixels = env.physics.render(height=270, width=500, camera_id=0)
            panel = Image.fromarray(pixels)
            canvas.paste(panel, (left, top + 34))
            color = REGIME_COLORS[REGIME_NAMES[regime]]
            draw.rectangle((left, top, left + 500, top + 34), fill=color)
            label = (
                f"{spec.key.replace('_', ' ')} | reward={record['reward']:.3f} | "
                f"recovery={record['adapted_control_weight']:.2f} | updates={int(record['cumulative_ttt_updates'])}"
            )
            draw.text((left + 8, top + 11), label, fill="white")
        frames.append(canvas)

    frames[0].save(
        OUTPUT,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=False,
    )
    print(f"Actual policy rollout written to {OUTPUT}")
    return OUTPUT


if __name__ == "__main__":
    render()
