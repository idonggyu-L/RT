"""Render a representative CartPole adaptation episode as an animated GIF."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from neuron_adaptation.cartpole import DEFAULT_REGIMES  # noqa: E402


MODELS = ("Adaptive HMM", "AdEx-gated HMM")
MODEL_COLORS = ("tab:blue", "tab:red")
REGIME_COLORS = ("#4c78a8", "#f58518", "#54a24b", "#e45756")


def render_video(root: Path = ROOT, frame_stride: int = 4, fps: int = 12) -> Path:
    source = root / "results_cartpole" / "sample_trajectories.csv"
    output = root / "results_cartpole" / "cartpole_adex_result.gif"
    trajectories = pd.read_csv(source)
    seed = int(trajectories["episode_seed"].min())
    frames = {
        model: trajectories.loc[
            (trajectories["episode_seed"] == seed)
            & (trajectories["model"] == model)
        ]
        .sort_values("step")
        .reset_index(drop=True)
        for model in MODELS
    }
    if any(frame.empty for frame in frames.values()):
        raise RuntimeError("Both adaptive controller trajectories are required")

    reference = frames[MODELS[0]]
    time = reference["time_s"].to_numpy()
    switch_steps = np.flatnonzero(
        np.r_[False, np.diff(reference["true_regime"].to_numpy()) != 0]
    )
    frame_indices = list(range(0, len(reference), frame_stride))
    if frame_indices[-1] != len(reference) - 1:
        frame_indices.append(len(reference) - 1)

    fig = plt.figure(figsize=(11, 7.2))
    grid = fig.add_gridspec(3, 1, height_ratios=[1.5, 1.0, 1.0], hspace=0.34)
    world = fig.add_subplot(grid[0])
    angle_axis = fig.add_subplot(grid[1])
    posterior_axis = fig.add_subplot(grid[2], sharex=angle_axis)
    fig.suptitle("Online CartPole adaptation: fixed-hazard vs AdEx-gated HMM")

    track_y = (0.45, -0.45)
    world.set_xlim(-2.6, 2.6)
    world.set_ylim(-0.85, 1.45)
    world.set_aspect("equal", adjustable="box")
    world.set_xticks([-2.4, 0.0, 2.4])
    world.set_yticks([])
    world.set_xlabel("Cart position (m)")
    for y in track_y:
        world.plot([-2.5, 2.5], [y, y], color="0.45", lw=1.2)
        world.axvline(-2.4, color="tab:red", ls="--", alpha=0.35)
        world.axvline(2.4, color="tab:red", ls="--", alpha=0.35)

    carts = []
    poles = []
    labels = []
    for model_index, (model, color, y) in enumerate(
        zip(MODELS, MODEL_COLORS, track_y)
    ):
        cart = Rectangle((-0.13, y - 0.07), 0.26, 0.14, color=color, alpha=0.85)
        world.add_patch(cart)
        pole, = world.plot([], [], color=color, lw=4, solid_capstyle="round")
        label = world.text(
            -2.55,
            y + 0.20,
            model,
            color=color,
            fontsize=10,
            weight="bold",
        )
        carts.append(cart)
        poles.append(pole)
        labels.append(label)
    status = world.text(
        0.99,
        0.95,
        "",
        transform=world.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )

    angle_lines = []
    posterior_lines = []
    for model, color in zip(MODELS, MODEL_COLORS):
        angle_line, = angle_axis.plot([], [], color=color, lw=1.8, label=model)
        posterior_line, = posterior_axis.plot(
            [], [], color=color, lw=1.8, label=model
        )
        angle_lines.append(angle_line)
        posterior_lines.append(posterior_line)
    for axis in (angle_axis, posterior_axis):
        for switch in switch_steps:
            axis.axvline(time[switch], color="black", ls=":", alpha=0.55)
        for regime_index in range(len(DEFAULT_REGIMES)):
            mask = reference["true_regime"].to_numpy() == regime_index
            if not mask.any():
                continue
            indices = np.flatnonzero(mask)
            axis.axvspan(
                time[indices[0]],
                time[indices[-1]],
                color=REGIME_COLORS[regime_index],
                alpha=0.055,
            )
    angle_axis.axhline(12.0, color="tab:red", ls="--", lw=1, alpha=0.6)
    angle_axis.axhline(-12.0, color="tab:red", ls="--", lw=1, alpha=0.6)
    angle_axis.set_xlim(time[0], time[-1])
    angle_axis.set_ylim(-3.0, 3.0)
    angle_axis.set_ylabel("Pole angle (deg)")
    angle_axis.legend(loc="upper left", ncol=2, fontsize=9)
    posterior_axis.set_ylim(-0.05, 1.05)
    posterior_axis.set_ylabel("True-regime posterior")
    posterior_axis.set_xlabel("Time (s)")
    posterior_axis.legend(loc="lower right", ncol=2, fontsize=9)
    event_scatter = posterior_axis.scatter(
        [], [], marker="x", color="tab:red", s=45, label="AdEx event"
    )
    time_cursors = [
        angle_axis.axvline(time[0], color="0.2", lw=1.2),
        posterior_axis.axvline(time[0], color="0.2", lw=1.2),
    ]

    true_posteriors = {}
    for model in MODELS:
        frame = frames[model]
        true_posteriors[model] = np.array(
            [
                row[f"posterior_{DEFAULT_REGIMES[int(row.true_regime)].name}"]
                for _, row in frame.iterrows()
            ]
        )
    event_steps = frames["AdEx-gated HMM"].loc[
        frames["AdEx-gated HMM"]["adex_event"], "step"
    ].to_numpy(int)

    def update(frame_number: int):
        step = frame_indices[frame_number]
        regime_index = int(reference.iloc[step]["true_regime"])
        regime = DEFAULT_REGIMES[regime_index]
        artists = [status, event_scatter, *time_cursors]
        for model_index, model in enumerate(MODELS):
            row = frames[model].iloc[step]
            x = float(row["position_m"])
            theta = np.deg2rad(float(row["angle_deg"]))
            y = track_y[model_index]
            visual_length = 1.05 * regime.half_length
            carts[model_index].set_xy((x - 0.13, y - 0.07))
            poles[model_index].set_data(
                [x, x + visual_length * np.sin(theta)],
                [y + 0.05, y + 0.05 + visual_length * np.cos(theta)],
            )
            angle_lines[model_index].set_data(
                time[: step + 1], frames[model]["angle_deg"].to_numpy()[: step + 1]
            )
            posterior_lines[model_index].set_data(
                time[: step + 1], true_posteriors[model][: step + 1]
            )
            artists.extend(
                [carts[model_index], poles[model_index], angle_lines[model_index], posterior_lines[model_index]]
            )
        visible_events = event_steps[event_steps <= step]
        if visible_events.size:
            event_scatter.set_offsets(
                np.column_stack(
                    [time[visible_events], np.full(len(visible_events), 1.02)]
                )
            )
        else:
            event_scatter.set_offsets(np.empty((0, 2)))
        for cursor in time_cursors:
            cursor.set_xdata([time[step], time[step]])
        gated = frames["AdEx-gated HMM"].iloc[step]
        status.set_text(
            f"t = {time[step]:.2f} s\n"
            f"regime: {regime.name}\n"
            f"AdEx posterior: {true_posteriors['AdEx-gated HMM'][step]:.3f}\n"
            f"gate event: {'YES' if bool(gated['adex_event']) else 'no'}"
        )
        status.get_bbox_patch().set_edgecolor(REGIME_COLORS[regime_index])
        return artists

    movie = animation.FuncAnimation(
        fig,
        update,
        frames=len(frame_indices),
        interval=1000 / fps,
        blit=False,
    )
    writer = animation.PillowWriter(fps=fps)
    movie.save(output, writer=writer, dpi=95)
    plt.close(fig)
    print(f"Animation written to {output}")
    return output


if __name__ == "__main__":
    render_video()

