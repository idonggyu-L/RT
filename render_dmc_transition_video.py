"""Render real MuJoCo DMC frames for the transition-only comparison."""

from __future__ import annotations

import os
import sys
from pathlib import Path


# On macOS this script must be launched with `mjpython`. Override a physics-only
# setting inherited from the training shell.
os.environ["MUJOCO_GL"] = "glfw"

import mujoco
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from neuron_adaptation.dmc_transition import (  # noqa: E402
    DMC_REGIMES,
    build_dmc_model,
    set_data_state,
)


MODELS = (
    "DMC Domain-randomized RL",
    "DMC All-regime robust RL",
    "DMC AdEx-HMM-RL",
)
COLORS = ((242, 142, 43), (145, 97, 176), (225, 87, 89))
REGIME_COLORS = (
    (76, 120, 168),
    (245, 133, 24),
    (84, 162, 75),
    (178, 121, 162),
    (228, 87, 86),
)


def _draw_series(
    draw: ImageDraw.ImageDraw,
    values: np.ndarray,
    step: int,
    bounds: tuple[int, int, int, int],
    color: tuple[int, int, int],
    y_limits: tuple[float, float],
) -> None:
    left, top, right, bottom = bounds
    if step < 1:
        return
    clipped = np.clip(values[: step + 1], y_limits[0], y_limits[1])
    x = left + np.arange(step + 1) / (len(values) - 1) * (right - left)
    y = bottom - (clipped - y_limits[0]) / (y_limits[1] - y_limits[0]) * (bottom - top)
    points = list(zip(x.astype(int), y.astype(int)))
    if len(points) > 1:
        draw.line(points, fill=color, width=3)


def render_video(
    root: Path = ROOT,
    frame_stride: int = 5,
    fps: int = 12,
) -> Path:
    source = root / "results_dmc_transition" / "representative_trajectories.csv"
    output = root / "results_dmc_transition" / "dmc_transition_result.gif"
    trajectories = pd.read_csv(source)
    selected = trajectories.loc[trajectories["scenario"] == "transition_only"]
    seed = int(selected["episode_seed"].min())
    frames = {
        model: selected.loc[
            (selected["model"] == model) & (selected["episode_seed"] == seed)
        ]
        .sort_values("step")
        .reset_index(drop=True)
        for model in MODELS
    }
    if any(frame.empty for frame in frames.values()):
        raise RuntimeError("Representative DMC trajectories are missing")

    reference = frames[MODELS[0]]
    true_regimes = reference["true_regime"].to_numpy(int)
    times = reference["time_s"].to_numpy()
    indices = list(range(0, len(reference), frame_stride))
    if indices[-1] != len(reference) - 1:
        indices.append(len(reference) - 1)

    models = [build_dmc_model(regime) for regime in DMC_REGIMES]
    data = [mujoco.MjData(model) for model in models]
    renderers = [mujoco.Renderer(model, height=300, width=400) for model in models]
    angle_values = {model: frame["angle_deg"].to_numpy() for model, frame in frames.items()}
    adaptive = frames["DMC AdEx-HMM-RL"]
    true_posterior = np.array(
        [
            row[f"posterior_{DMC_REGIMES[int(row.true_regime)].name}"]
            for _, row in adaptive.iterrows()
        ]
    )
    event_steps = set(adaptive.loc[adaptive["adex_event"], "step"].astype(int))
    output_frames = []

    for step in indices:
        regime_index = int(true_regimes[step])
        renderer = renderers[regime_index]
        model = models[regime_index]
        panel_images = []
        for controller, color in zip(MODELS, COLORS):
            row = frames[controller].iloc[step]
            state = np.array(
                [
                    row["position_m"],
                    row["velocity_m_s"],
                    np.deg2rad(row["angle_deg"]),
                    np.deg2rad(row["angular_velocity_deg_s"]),
                ]
            )
            set_data_state(model, data[regime_index], state, float(row["time_s"]))
            renderer.update_scene(data[regime_index], camera="fixed")
            panel = Image.fromarray(renderer.render().copy())
            panel_draw = ImageDraw.Draw(panel)
            failed = bool(row["failed"])
            panel_draw.rectangle((0, 0, 400, 27), fill=(255, 255, 255))
            label = controller + ("  [FAILED]" if failed else "")
            panel_draw.text((8, 7), label, fill=color)
            panel_images.append(panel)

        canvas = Image.new("RGB", (1200, 650), "white")
        for index, panel in enumerate(panel_images):
            canvas.paste(panel, (400 * index, 35))
        draw = ImageDraw.Draw(canvas)
        regime = DMC_REGIMES[regime_index]
        draw.rectangle((0, 0, 1200, 35), fill=REGIME_COLORS[regime_index])
        draw.text(
            (12, 11),
            f"Official DMC CartPole | t={times[step]:.2f}s | transition={regime.name}",
            fill="white",
        )

        angle_bounds = (60, 365, 1140, 500)
        posterior_bounds = (60, 540, 1140, 625)
        for bounds in (angle_bounds, posterior_bounds):
            draw.rectangle(bounds, outline=(80, 80, 80), width=1)
        draw.text((8, 370), "angle", fill=(20, 20, 20))
        draw.text((8, 386), "(deg)", fill=(20, 20, 20))
        draw.text((3, 555), "true-mode", fill=(20, 20, 20))
        draw.text((8, 571), "posterior", fill=(20, 20, 20))
        switches = np.flatnonzero(np.diff(true_regimes) != 0) + 1
        for switch in switches:
            x = int(
                angle_bounds[0]
                + switch / (len(reference) - 1) * (angle_bounds[2] - angle_bounds[0])
            )
            draw.line((x, angle_bounds[1], x, angle_bounds[3]), fill=(90, 90, 90), width=1)
            draw.line((x, posterior_bounds[1], x, posterior_bounds[3]), fill=(90, 90, 90), width=1)
        for threshold in (-12.0, 12.0):
            y = int(
                angle_bounds[3]
                - (threshold + 15.0) / 30.0 * (angle_bounds[3] - angle_bounds[1])
            )
            draw.line((angle_bounds[0], y, angle_bounds[2], y), fill=(220, 80, 80), width=1)
        for controller, color in zip(MODELS, COLORS):
            _draw_series(
                draw,
                angle_values[controller],
                step,
                angle_bounds,
                color,
                (-15.0, 15.0),
            )
        _draw_series(
            draw,
            true_posterior,
            step,
            posterior_bounds,
            COLORS[-1],
            (0.0, 1.0),
        )
        visible_events = [event for event in event_steps if event <= step]
        for event in visible_events:
            x = int(
                posterior_bounds[0]
                + event / 999 * (posterior_bounds[2] - posterior_bounds[0])
            )
            draw.line((x - 3, 542, x + 3, 548), fill=(0, 0, 0), width=2)
            draw.line((x - 3, 548, x + 3, 542), fill=(0, 0, 0), width=2)
        cursor_x = int(angle_bounds[0] + step / 999 * (angle_bounds[2] - angle_bounds[0]))
        draw.line((cursor_x, angle_bounds[1], cursor_x, angle_bounds[3]), fill=(0, 0, 0), width=2)
        draw.line((cursor_x, posterior_bounds[1], cursor_x, posterior_bounds[3]), fill=(0, 0, 0), width=2)
        draw.text(
            (875, 515),
            f"AdEx posterior={true_posterior[step]:.3f} | gate={'YES' if step in event_steps else 'no'}",
            fill=COLORS[-1],
        )
        output_frames.append(canvas)

    for renderer in renderers:
        renderer.close()
    output_frames[0].save(
        output,
        save_all=True,
        append_images=output_frames[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=False,
    )
    print(f"DMC animation written to {output}")
    return output


if __name__ == "__main__":
    render_video()
