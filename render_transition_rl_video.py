"""Render the transition-only RL comparison as an animated GIF."""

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


MODELS = ("Domain-randomized RL", "All-regime robust RL", "AdEx-HMM-RL")
COLORS = ("tab:orange", "tab:purple", "tab:red")
TRACK_LEVELS = (0.75, 0.0, -0.75)
REGIME_COLORS = ("#4c78a8", "#f58518", "#54a24b", "#e45756")


def render_video(root: Path = ROOT, frame_stride: int = 4, fps: int = 12) -> Path:
    source = root / "results_transition_rl" / "representative_trajectories.csv"
    output = root / "results_transition_rl" / "transition_rl_result.gif"
    all_trajectories = pd.read_csv(source)
    selected = all_trajectories.loc[
        all_trajectories["scenario"] == "transition_only"
    ]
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
        raise RuntimeError("The representative transition-only trajectories are missing")

    reference = frames[MODELS[0]]
    time = reference["time_s"].to_numpy()
    regimes = reference["true_regime"].to_numpy(int)
    switch_steps = np.flatnonzero(np.r_[False, np.diff(regimes) != 0])
    frame_indices = list(range(0, len(reference), frame_stride))
    if frame_indices[-1] != len(reference) - 1:
        frame_indices.append(len(reference) - 1)

    fig = plt.figure(figsize=(11, 8.2))
    grid = fig.add_gridspec(3, 1, height_ratios=(1.65, 1.0, 1.0), hspace=0.34)
    world = fig.add_subplot(grid[0])
    angle_axis = fig.add_subplot(grid[1])
    posterior_axis = fig.add_subplot(grid[2], sharex=angle_axis)
    fig.suptitle("Abrupt transition shift: stationary RL vs AdEx-HMM-RL")

    world.set_xlim(-2.6, 2.6)
    world.set_ylim(-1.05, 1.65)
    world.set_aspect("equal", adjustable="box")
    world.set_yticks([])
    world.set_xlabel("Cart position (m)")
    for y in TRACK_LEVELS:
        world.plot([-2.5, 2.5], [y, y], color="0.5", lw=1.0)
        world.axvline(-2.4, color="tab:red", ls="--", alpha=0.25)
        world.axvline(2.4, color="tab:red", ls="--", alpha=0.25)

    carts = []
    poles = []
    model_labels = []
    for model, color, y in zip(MODELS, COLORS, TRACK_LEVELS):
        cart = Rectangle((-0.14, y - 0.07), 0.28, 0.14, color=color, alpha=0.85)
        world.add_patch(cart)
        pole, = world.plot([], [], color=color, lw=4, solid_capstyle="round")
        label = world.text(-2.55, y + 0.18, model, color=color, weight="bold", fontsize=9)
        carts.append(cart)
        poles.append(pole)
        model_labels.append(label)
    status = world.text(
        0.99,
        0.96,
        "",
        transform=world.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.92},
    )

    angle_lines = []
    for model, color in zip(MODELS, COLORS):
        line, = angle_axis.plot([], [], color=color, lw=1.8, label=model)
        angle_lines.append(line)
    for axis in (angle_axis, posterior_axis):
        for switch in switch_steps:
            axis.axvline(time[switch], color="black", ls=":", alpha=0.6)
        for regime_index in range(len(DEFAULT_REGIMES)):
            indices = np.flatnonzero(regimes == regime_index)
            if indices.size:
                axis.axvspan(
                    time[indices[0]],
                    time[indices[-1]],
                    color=REGIME_COLORS[regime_index],
                    alpha=0.055,
                )
    angle_axis.axhline(12.0, color="tab:red", ls="--", lw=1)
    angle_axis.axhline(-12.0, color="tab:red", ls="--", lw=1)
    angle_axis.set_xlim(time[0], time[-1])
    angle_axis.set_ylim(-14.5, 14.5)
    angle_axis.set_ylabel("Pole angle (deg)")
    angle_axis.legend(loc="upper left", ncol=3, fontsize=8)

    adaptive = frames["AdEx-HMM-RL"]
    true_posterior = np.array(
        [
            row[f"posterior_{DEFAULT_REGIMES[int(row.true_regime)].name}"]
            for _, row in adaptive.iterrows()
        ]
    )
    posterior_line, = posterior_axis.plot(
        [], [], color="tab:red", lw=2, label="AdEx-HMM true-mode posterior"
    )
    event_scatter = posterior_axis.scatter(
        [], [], color="black", marker="x", s=40, label="AdEx gate event"
    )
    event_steps = adaptive.loc[adaptive["adex_event"], "step"].to_numpy(int)
    posterior_axis.set_ylim(-0.05, 1.08)
    posterior_axis.set_ylabel("Posterior")
    posterior_axis.set_xlabel("Time (s)")
    posterior_axis.legend(loc="lower right", fontsize=8)
    cursors = [
        angle_axis.axvline(time[0], color="0.2", lw=1.1),
        posterior_axis.axvline(time[0], color="0.2", lw=1.1),
    ]

    def update(frame_number: int):
        step = frame_indices[frame_number]
        regime_index = int(regimes[step])
        regime = DEFAULT_REGIMES[regime_index]
        artists = [status, posterior_line, event_scatter, *cursors]
        failure_labels = []
        for index, model in enumerate(MODELS):
            row = frames[model].iloc[step]
            x = float(row["position_m"])
            theta = np.deg2rad(float(row["angle_deg"]))
            y = TRACK_LEVELS[index]
            length = 1.05 * regime.half_length
            carts[index].set_xy((x - 0.14, y - 0.07))
            poles[index].set_data(
                [x, x + length * np.sin(theta)],
                [y + 0.05, y + 0.05 + length * np.cos(theta)],
            )
            angle_lines[index].set_data(
                time[: step + 1], frames[model]["angle_deg"].to_numpy()[: step + 1]
            )
            failed = bool(row["failed"])
            model_labels[index].set_text(model + ("  [FAILED]" if failed else ""))
            if failed:
                failure_labels.append(model)
            artists.extend([carts[index], poles[index], angle_lines[index], model_labels[index]])
        posterior_line.set_data(time[: step + 1], true_posterior[: step + 1])
        visible_events = event_steps[event_steps <= step]
        if visible_events.size:
            event_scatter.set_offsets(
                np.column_stack([time[visible_events], np.full(len(visible_events), 1.02)])
            )
        else:
            event_scatter.set_offsets(np.empty((0, 2)))
        for cursor in cursors:
            cursor.set_xdata([time[step], time[step]])
        status.set_text(
            f"t = {time[step]:.2f} s\n"
            f"transition mode: {regime.name}\n"
            f"AdEx-HMM posterior: {true_posterior[step]:.3f}\n"
            f"failed: {', '.join(failure_labels) if failure_labels else 'none'}"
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
    movie.save(output, writer=animation.PillowWriter(fps=fps), dpi=95)
    plt.close(fig)
    print(f"Animation written to {output}")
    return output


if __name__ == "__main__":
    render_video()

