"""Render an animated four-task result dashboard from holdout trajectories."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results_dmc_four_task" / "representative_trajectories.csv"
OUTPUT = ROOT / "results_dmc_four_task" / "four_task_result.gif"
TASKS = ("cartpole_balance", "point_mass_easy", "reacher_easy", "reacher_hard")
CONTROLLERS = ("Frozen", "Threshold-TTT", "AdEx-TTT", "AdEx+Bayes-TTT")
COLORS = {
    "Frozen": (110, 110, 110),
    "Threshold-TTT": (76, 120, 168),
    "AdEx-TTT": (225, 87, 89),
    "AdEx+Bayes-TTT": (84, 162, 75),
}
REGIME_COLORS = {
    "nominal": (76, 120, 168),
    "mass_damping": (245, 133, 24),
    "gain_loss": (178, 121, 162),
    "reverse_delay": (225, 87, 89),
    "nominal_return": (84, 162, 75),
}


def _series(draw, values, step, bounds, color):
    left, top, right, bottom = bounds
    if step < 1:
        return
    x = left + np.arange(step + 1) / (len(values) - 1) * (right - left)
    clipped = np.clip(values[: step + 1], 0, 1)
    y = bottom - clipped * (bottom - top)
    draw.line(list(zip(x.astype(int), y.astype(int))), fill=color, width=3)


def render(frame_stride: int = 10, fps: int = 10) -> Path:
    data = pd.read_csv(SOURCE)
    seed = int(data["episode_seed"].min())
    data = data.loc[data["episode_seed"] == seed]
    table = {
        (task, controller): data.loc[
            (data["task"] == task) & (data["controller"] == controller)
        ].sort_values("step").reset_index(drop=True)
        for task in TASKS for controller in CONTROLLERS
    }
    horizon = min(len(frame) for frame in table.values())
    frames = []
    indices = list(range(0, horizon, frame_stride))
    if indices[-1] != horizon - 1:
        indices.append(horizon - 1)
    reference = table[(TASKS[0], CONTROLLERS[0])]
    for step in indices:
        regime = str(reference.iloc[step]["regime_name"])
        canvas = Image.new("RGB", (1200, 800), "white")
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, 1200, 52), fill=REGIME_COLORS[regime])
        draw.text(
            (18, 17),
            f"4-task DMC hidden-transition benchmark | step={step} | {regime}",
            fill="white",
        )
        for panel, task in enumerate(TASKS):
            row, column = divmod(panel, 2)
            x0, y0 = 35 + column * 585, 78 + row * 350
            x1, y1 = x0 + 545, y0 + 305
            graph = (x0 + 45, y0 + 42, x1 - 10, y1 - 52)
            draw.rectangle((x0, y0, x1, y1), outline=(80, 80, 80), width=2)
            draw.text((x0 + 12, y0 + 12), task.replace("_", " "), fill=(20, 20, 20))
            draw.rectangle(graph, outline=(170, 170, 170), width=1)
            threshold_y = int(graph[3] - .8 * (graph[3] - graph[1]))
            draw.line((graph[0], threshold_y, graph[2], threshold_y), fill=(210, 210, 210), width=1)
            cursor = int(graph[0] + step / (horizon - 1) * (graph[2] - graph[0]))
            draw.line((cursor, graph[1], cursor, graph[3]), fill=(0, 0, 0), width=1)
            labels = []
            for controller in CONTROLLERS:
                frame = table[(task, controller)]
                _series(draw, frame["reward"].to_numpy(), step, graph, COLORS[controller])
                labels.append(f"{controller}: {frame.iloc[step]['reward']:.2f}")
            for index, (controller, label) in enumerate(zip(CONTROLLERS, labels)):
                lx = x0 + 12 + (index % 2) * 265
                ly = y1 - 40 + (index // 2) * 18
                draw.text((lx, ly), label, fill=COLORS[controller])
            draw.text((x0 + 3, graph[1] - 5), "1", fill=(90, 90, 90))
            draw.text((x0 + 3, graph[3] - 8), "0", fill=(90, 90, 90))
        draw.text(
            (35, 778),
            "Frozen gray | Threshold blue | AdEx red | AdEx+Bayes green | dashed level = success reward 0.8",
            fill=(70, 70, 70),
        )
        frames.append(canvas)
    frames[0].save(
        OUTPUT,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=False,
    )
    print(f"Animation written to {OUTPUT}")
    return OUTPUT


if __name__ == "__main__":
    render()
