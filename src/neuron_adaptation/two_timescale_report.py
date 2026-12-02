"""Figures and summary tables for the two-timescale ablation experiment."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CONDITION_STYLE = {
    # name: (color, linestyle) - related ablations share a hue, "w/o" variants are dashed
    "Frozen": ("#8c8c8c", "-"),
    "Fast (AdEx)": ("#257de0", "-"),
    "Fast w/o SFA": ("#257de0", "--"),
    "Slow (Arbitration)": ("#f47230", "-"),
    "Slow w/o consolidation": ("#f47230", "--"),
    "Fast+Slow": ("#6a4ce2", "-"),
}
ADAPTIVE = [name for name in CONDITION_STYLE if name != "Frozen"]
TIME_BANDS = ((0, 50), (50, 300), (300, 1000), (1000, 3000), (3000, 8000))

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666", "font.size": 9,
    "legend.frameon": False,
})


def _load_traces(output: Path) -> dict[tuple[str, str, str, int, str], np.ndarray]:
    traces = {}
    with np.load(output / "long_exposure_traces.npz") as archive:
        for key in archive.files:
            task, family, condition, seed, kind = key.split("|")
            traces[(task, family, condition, int(seed), kind)] = archive[key]
    return traces


def _paired_deltas(traces, kind: str = "reward") -> pd.DataFrame:
    """Per-step reward difference from Frozen, paired on task/family/seed."""
    rows = []
    for (task, family, condition, seed, k), values in traces.items():
        if k != kind or condition == "Frozen":
            continue
        frozen = traces[(task, family, "Frozen", seed, kind)]
        rows.append({"task": task, "family": family, "condition": condition, "seed": seed,
                     "delta": values.astype(float) - frozen.astype(float)})
    return pd.DataFrame(rows)


def band_table(traces) -> pd.DataFrame:
    deltas = _paired_deltas(traces)
    rows = []
    for row in deltas.itertuples(index=False):
        for start, stop in TIME_BANDS:
            rows.append({"task": row.task, "family": row.family, "condition": row.condition,
                         "seed": row.seed, "band": f"{start}-{stop}", "delta": float(row.delta[start:stop].mean())})
    return pd.DataFrame(rows)


def _log_bins(length: int) -> np.ndarray:
    return np.unique(np.round(np.geomspace(1, length, 28)).astype(int))


def _binned(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.array([values[a - 1:b].mean() for a, b in zip(edges[:-1], edges[1:])])


def figure_timescales(traces, path: Path) -> None:
    deltas = _paired_deltas(traces)
    spikes = {key: value for key, value in traces.items() if key[-1] == "spikes"}
    pmb = {key: value for key, value in traces.items() if key[-1] == "p_mb"}
    tasks = sorted(deltas["task"].unique())
    length = len(deltas["delta"].iloc[0])
    edges = _log_bins(length)
    centers = np.sqrt(edges[:-1] * edges[1:])
    fig, axes = plt.subplots(3, len(tasks), figsize=(5.2 * len(tasks), 9.0), sharex=True)
    for column, task in enumerate(tasks):
        ax = axes[0, column]
        for condition in ADAPTIVE:
            selected = deltas[(deltas.task == task) & (deltas.condition == condition)]
            curves = np.array([_binned(d, edges) for d in selected["delta"]])
            mean, se = curves.mean(0), curves.std(0, ddof=1) / np.sqrt(len(curves))
            color, style = CONDITION_STYLE[condition]
            ax.plot(centers, mean, color=color, ls=style, lw=2, label=condition)
            ax.fill_between(centers, mean - se, mean + se, color=color, alpha=0.12, lw=0)
        ax.axhline(0, color="#191919", lw=0.8)
        ax.set_title(f"{task}: reward gain over Frozen")
        ax.set_ylabel("Δ reward (mean ± SE)")
        ax = axes[1, column]
        for condition in ("Fast (AdEx)", "Fast w/o SFA", "Fast+Slow"):
            curves = np.array([_binned(v.astype(float), edges) for k, v in spikes.items() if k[0] == task and k[2] == condition])
            color, style = CONDITION_STYLE[condition]
            ax.plot(centers, curves.mean(0), color=color, ls=style, lw=2, label=condition)
        ax.set_ylabel("AdEx spikes / step")
        ax.set_title("Neural path activity (metabolic cost)")
        ax = axes[2, column]
        for condition in ("Slow (Arbitration)", "Slow w/o consolidation", "Fast+Slow"):
            curves = np.array([_binned(v.astype(float), edges) for k, v in pmb.items() if k[0] == task and k[2] == condition])
            color, style = CONDITION_STYLE[condition]
            ax.plot(centers, curves.mean(0), color=color, ls=style, lw=2, label=condition)
        ax.set_ylabel("p_MB (model-based control)")
        ax.set_title("Cognitive arbitration state")
        ax.set_xlabel("steps since transition change (log)")
        for row in range(3):
            axes[row, column].set_xscale("log")
    axes[0, 0].legend(ncol=2, fontsize=8)
    axes[1, 0].legend(fontsize=8)
    axes[2, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def figure_duration(sweep: pd.DataFrame, path: Path) -> pd.DataFrame:
    frozen = sweep[sweep.condition == "Frozen"].set_index(["task", "family", "duration", "seed"])
    merged = sweep[sweep.condition != "Frozen"].join(
        frozen[["reward_during", "reward_post"]], on=["task", "family", "duration", "seed"], rsuffix="_frozen")
    merged["delta_during"] = merged.reward_during - merged.reward_during_frozen
    merged["delta_post"] = merged.reward_post - merged.reward_post_frozen
    summary = merged.groupby(["task", "condition", "duration"]).agg(
        delta_during=("delta_during", "mean"), se=("delta_during", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
        delta_post=("delta_post", "mean"), spikes=("spikes_during", "mean"), p_mb=("p_mb_during", "mean"),
    ).reset_index()
    tasks = sorted(summary.task.unique())
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.2 * len(tasks), 3.8), sharey=True)
    for ax, task in zip(np.atleast_1d(axes), tasks):
        for condition in ADAPTIVE:
            data = summary[(summary.task == task) & (summary.condition == condition)].sort_values("duration")
            color, style = CONDITION_STYLE[condition]
            ax.errorbar(data.duration, data.delta_during, yerr=data.se, color=color, ls=style, lw=2,
                        marker="o", ms=4, capsize=2, label=condition)
        ax.axhline(0, color="#191919", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("perturbation duration (steps, log)")
        ax.set_title(f"{task}: mean gain during perturbation")
    np.atleast_1d(axes)[0].set_ylabel("Δ reward vs Frozen")
    np.atleast_1d(axes)[0].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return summary


def figure_reexposure(reexposure: pd.DataFrame, path: Path) -> pd.DataFrame:
    metrics = ["first_exposure", "late_exposure", "aftereffect", "second_exposure"]
    frozen = reexposure[reexposure.condition == "Frozen"].set_index(["task", "family", "seed"])[metrics]
    merged = reexposure.join(frozen, on=["task", "family", "seed"], rsuffix="_frozen")
    for metric in metrics:
        merged[f"d_{metric}"] = merged[metric] - merged[f"{metric}_frozen"]
    merged["savings"] = merged.second_exposure - merged.first_exposure
    summary = merged.groupby("condition", sort=False).agg(
        **{f"d_{m}": (f"d_{m}", "mean") for m in metrics},
        savings=("savings", "mean"),
        savings_se=("savings", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
        spikes_first=("spikes_first", "mean"), spikes_late=("spikes_late", "mean"),
        spikes_second=("spikes_second", "mean"),
    ).reset_index()
    labels = ["1st exposure\n(first 200)", "late exposure\n(last 1000)", "after-effect\n(washout 200)", "re-exposure\n(first 200)"]
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    width = 0.8 / len(ADAPTIVE)
    for index, condition in enumerate(ADAPTIVE):
        row = summary[summary.condition == condition].iloc[0]
        color, style = CONDITION_STYLE[condition]
        positions = np.arange(len(metrics)) + (index - (len(ADAPTIVE) - 1) / 2) * width
        ax.bar(positions, [row[f"d_{m}"] for m in metrics], width=width * 0.9, color=color,
               alpha=1.0 if style == "-" else 0.45, label=condition, edgecolor="white", linewidth=1)
    ax.axhline(0, color="#191919", lw=0.8)
    ax.set_xticks(np.arange(len(metrics)), labels)
    ax.set_ylabel("Δ reward vs Frozen")
    ax.set_title("Re-exposure protocol (A 4000 → nominal 2000 → A 1000), all tasks/families")
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return summary


def figure_traces(trajectories: pd.DataFrame, path: Path, task: str, family: str) -> None:
    frame = trajectories[(trajectories.task == task) & (trajectories.family == family)]
    conditions = ["Frozen", "Fast (AdEx)", "Slow (Arbitration)", "Fast+Slow"]
    fig, axes = plt.subplots(4, 1, figsize=(11, 8.5), sharex=True)
    smooth = lambda x, k=50: pd.Series(x).rolling(k, min_periods=1).mean().to_numpy()
    for condition in conditions:
        data = frame[frame.condition == condition]
        if data.empty:
            continue
        color, style = CONDITION_STYLE[condition]
        axes[0].plot(data.step, smooth(data.reward), color=color, ls=style, lw=1.6, label=condition)
        if condition in ("Fast (AdEx)", "Fast+Slow"):
            axes[1].plot(data.step, smooth(data.spikes), color=color, lw=1.6, label=condition)
        if condition in ("Slow (Arbitration)", "Fast+Slow"):
            axes[2].plot(data.step, data.p_mb, color=color, lw=1.6, label=condition)
            axes[3].plot(data.step, smooth(data.habit_correction), color=color, lw=1.6, label=condition)
    active = frame[frame.condition == "Frozen"]
    perturbed = active.active.to_numpy() != "nominal"
    edges = np.flatnonzero(np.diff(np.r_[0, perturbed.astype(int), 0]))
    for ax in axes:
        for start, stop in zip(edges[::2], edges[1::2]):
            ax.axvspan(active.step.iloc[start], active.step.iloc[stop - 1], color="#f2a600", alpha=0.10, lw=0)
    axes[0].set_ylabel("reward (50-step mean)")
    axes[1].set_ylabel("AdEx spikes / step")
    axes[2].set_ylabel("p_MB")
    axes[3].set_ylabel("|habit correction|")
    axes[3].set_xlabel("step (shaded: hidden transition change)")
    axes[0].set_title(f"{task}, {family}: short-term neural vs long-term cognitive adaptation")
    for ax in axes:
        ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _markdown(frame: pd.DataFrame, floatfmt: str = ".3f") -> str:
    header = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "|".join("---" if frame[c].dtype == object else "---:" for c in frame.columns) + "|"
    lines = [header, rule]
    for row in frame.itertuples(index=False):
        cells = [format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(output: Path, cfg) -> None:
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    traces = _load_traces(output)
    sweep = pd.read_csv(output / "duration_sweep.csv")
    reexposure = pd.read_csv(output / "reexposure.csv")
    trajectories = pd.read_csv(output / "representative_trajectories.csv.gz")

    figure_timescales(traces, figures / "timescale_bands.png")
    duration = figure_duration(sweep, figures / "duration_sweep.png")
    savings = figure_reexposure(reexposure, figures / "reexposure.png")
    for task in trajectories.task.unique():
        for family in trajectories.family.unique():
            figure_traces(trajectories, figures / f"traces_{task}_{family}.png", task, family)

    bands = band_table(traces)
    band_summary = bands.groupby(["task", "condition", "band"], sort=False).delta.mean().unstack("band").reset_index()
    band_all = bands.groupby(["condition", "band"], sort=False).delta.mean().unstack("band").reset_index()
    family_bands = bands.groupby(["family", "condition", "band"], sort=False).delta.mean().unstack("band").reset_index()
    band_summary.to_csv(output / "timescale_bands.csv", index=False)
    duration.to_csv(output / "duration_summary.csv", index=False)
    savings.to_csv(output / "reexposure_summary.csv", index=False)

    lines = [
        "# Two-timescale transition adaptation (ablation study)", "",
        "Δ = tracking reward minus Frozen, paired on task/family/seed. "
        f"Seeds {list(cfg.seeds)}, families wind/friction/mass/gain.", "",
        "## 1. Gain by time since the change (8000-step exposure)", "",
        "### All tasks and families", "", _markdown(band_all), "",
    ]
    for task in band_summary.task.unique():
        lines += [f"### {task}", "", _markdown(band_summary[band_summary.task == task].drop(columns="task")), ""]
    lines += ["### By family (both tasks)", "", _markdown(family_bands), ""]
    lines += ["## 2. Duration sweep (mean Δ during the perturbation)", ""]
    pivot = duration.pivot_table(index=["task", "condition"], columns="duration", values="delta_during").reset_index()
    pivot.columns = [str(c) for c in pivot.columns]
    lines += [_markdown(pivot), ""]
    lines += ["## 3. Re-exposure: savings and after-effects", "", _markdown(savings), ""]
    lines += [
        "Figures: `figures/timescale_bands.png`, `figures/duration_sweep.png`, "
        "`figures/reexposure.png`, `figures/traces_*.png`.", "",
    ]
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Recurrence (memory) experiment
# --------------------------------------------------------------------------

MEMORY_STYLE = {
    "Frozen": ("#8c8c8c", "-"),
    "Fast (AdEx)": ("#257de0", "-"),
    "Slow (Arbitration)": ("#f47230", "-"),
    "Slow+Memory": ("#00b894", "-"),
    "Slow+Memory w/o consolidation": ("#00b894", "--"),
    "Fast+Slow": ("#6a4ce2", "--"),
    "Fast+Slow+Memory": ("#6a4ce2", "-"),
}
MEMORY_ADAPTIVE = [name for name in MEMORY_STYLE if name != "Frozen"]
KEYS = ["task", "family", "seed"]


def _window_columns(cfg) -> list[str]:
    return [f"{a}_{b}" for a, b in cfg.windows]


def recurrence_tables(data: pd.DataFrame, cfg) -> dict[str, pd.DataFrame]:
    windows = _window_columns(cfg)
    tables = {}
    se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
    # Savings = loss on first exposure - loss on re-exposure (loss vs the unperturbed
    # reference episode in the same window).  Positive = recurrence handled better.
    savings = data[data.protocol.isin(["A-wash-A", "A-B-A"])].copy()
    for w in windows:
        savings[f"savings_{w}"] = savings[f"loss_first_{w}"] - savings[f"loss_second_{w}"]
    tables["savings"] = savings.groupby(["protocol", "condition"], sort=False).agg(
        **{f"net_{w}": (f"savings_{w}", "mean") for w in windows},
        **{f"se_{w}": (f"savings_{w}", se) for w in windows},
    ).reset_index()
    tables["savings_by_task"] = savings.groupby(["protocol", "task", "condition"], sort=False).agg(
        **{f"net_{w}": (f"savings_{w}", "mean") for w in windows}).reset_index()
    tables["loss"] = data.groupby(["protocol", "condition"], sort=False).agg(
        **{f"loss_first_{w}": (f"loss_first_{w}", "mean") for w in windows},
        **{f"loss_second_{w}": (f"loss_second_{w}", "mean") for w in windows},
    ).reset_index()

    # Specificity: loss on a novel B after A vs loss on a naive first exposure to B
    # (first phase of the A-wash-A run whose A is that family).  ~0 = specific memory,
    # negative = interference from A's memory.
    awb = data[data.protocol == "A-wash-B"].copy()
    naive = data[data.protocol == "A-wash-A"].drop(columns="partner").rename(columns={"family": "partner"})
    naive = naive.set_index(["task", "partner", "seed", "condition"])[[f"loss_first_{w}" for w in windows]]
    transfer = awb.join(naive, on=["task", "partner", "seed", "condition"], rsuffix="_naive")
    for w in windows:
        transfer[f"transfer_{w}"] = transfer[f"loss_first_{w}_naive"] - transfer[f"loss_second_{w}"]
    tables["transfer"] = transfer.groupby("condition", sort=False).agg(
        **{f"net_{w}": (f"transfer_{w}", "mean") for w in windows},
        **{f"se_{w}": (f"transfer_{w}", se) for w in windows},
    ).reset_index()

    # Absolute performance on the probe vs Frozen.
    frozen = data[data.condition == "Frozen"].set_index(KEYS + ["protocol"])[[f"second_{w}" for w in windows] + ["washout_0_200"]]
    merged = data.join(frozen, on=KEYS + ["protocol"], rsuffix="_frozen")
    for w in windows:
        merged[f"d_second_{w}"] = merged[f"second_{w}"] - merged[f"second_{w}_frozen"]
    merged["d_washout"] = merged["washout_0_200"] - merged["washout_0_200_frozen"]
    tables["absolute"] = merged.groupby(["protocol", "condition"], sort=False).agg(
        **{f"d_second_{w}": (f"d_second_{w}", "mean") for w in windows},
        d_washout_0_200=("d_washout", "mean"),
    ).reset_index()

    memory = data[data.condition.str.contains("Memory")]
    tables["memory"] = memory.groupby(["task", "protocol", "condition"], sort=False).agg(
        slots=("slot_count", "mean"),
        a_learned=("a_slot_is_learned", "mean"),
        recall_rate=("recalled_a", "mean"),
        recall_latency=("recall_latency", "median"),
        b_separated=("b_separated", "mean"),
    ).reset_index()
    return tables


def figure_savings(tables: dict[str, pd.DataFrame], cfg, path: Path) -> None:
    windows = _window_columns(cfg)
    panels = [("A-wash-A", "savings", "Savings: A → washout → A"),
              ("A-B-A", "savings", "Savings after interference: A → B → A"),
              (None, "transfer", "Specificity: A → washout → novel B")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0), sharey=True)
    width = 0.8 / len(MEMORY_ADAPTIVE)
    for ax, (protocol, key, title) in zip(axes, panels):
        table = tables[key]
        if protocol:
            table = table[table.protocol == protocol]
        for index, condition in enumerate(MEMORY_ADAPTIVE):
            row = table[table.condition == condition]
            if row.empty:
                continue
            row = row.iloc[0]
            color, style = MEMORY_STYLE[condition]
            positions = np.arange(len(windows)) + (index - (len(MEMORY_ADAPTIVE) - 1) / 2) * width
            errors = [row.get(f"se_{w}", 0.0) for w in windows]
            ax.bar(positions, [row[f"net_{w}"] for w in windows], width=width * 0.9, color=color,
                   alpha=1.0 if style == "-" else 0.45, yerr=errors, capsize=1.5,
                   edgecolor="white", linewidth=1, label=condition, error_kw={"lw": 0.8, "ecolor": "#666666"})
        ax.axhline(0, color="#191919", lw=0.8)
        ax.set_xticks(np.arange(len(windows)), [f"steps {w.replace('_', '–')}" for w in windows])
        ax.set_title(title)
    axes[0].set_ylabel("loss reduction vs first/naive exposure")
    axes[0].legend(fontsize=7.5, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def figure_aba_traces(trajectories: pd.DataFrame, path: Path, task: str, family: str) -> None:
    frame = trajectories[(trajectories.task == task) & (trajectories.family == family)]
    conditions = ["Frozen", "Fast (AdEx)", "Slow (Arbitration)", "Slow+Memory", "Fast+Slow+Memory"]
    smooth = lambda x, k=50: pd.Series(x).rolling(k, min_periods=1).mean().to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.0), sharex=True)
    for condition in conditions:
        data = frame[frame.condition == condition]
        if data.empty:
            continue
        color, style = MEMORY_STYLE[condition]
        axes[0].plot(data.step, smooth(data.reward), color=color, ls=style, lw=1.5, label=condition)
        if "Memory" in condition:
            axes[1].step(data.step, data.slot, color=color, lw=1.5, where="post", label=condition)
        if "Slow" in condition:
            axes[2].plot(data.step, data.p_mb, color=color, lw=1.5, label=condition)
    reference = frame[frame.condition == "Frozen"]
    labels = reference.active.to_numpy()
    changes = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
    bounds = list(changes) + [len(labels)]
    tints = {}
    palette = ["#f2a600", "#ee7fac", "#00b894", "#257de0"]
    for start, stop in zip(bounds[:-1], bounds[1:]):
        name = labels[start]
        if name == "nominal":
            continue
        tint = tints.setdefault(name, palette[len(tints) % len(palette)])
        for ax in axes:
            ax.axvspan(reference.step.iloc[start], reference.step.iloc[stop - 1], color=tint, alpha=0.10, lw=0)
        axes[0].text(reference.step.iloc[start] + 30, 1.02, name, fontsize=8, color="#666666", va="bottom")
    axes[0].set_ylabel("reward (50-step mean)")
    axes[0].set_ylim(-0.02, 1.12)
    axes[1].set_ylabel("active memory slot")
    axes[2].set_ylabel("p_MB")
    axes[2].set_xlabel("step")
    axes[0].set_title(f"{task}: A ({family}) → B → A — context memory recall")
    for ax in axes:
        ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def write_recurrence_report(output: Path, cfg) -> None:
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    data = pd.read_csv(output / "recurrence.csv")
    tables = recurrence_tables(data, cfg)
    figure_savings(tables, cfg, figures / "savings.png")
    trajectories = pd.read_csv(output / "aba_trajectories.csv.gz")
    for task in trajectories.task.unique():
        for family in trajectories.family.unique():
            figure_aba_traces(trajectories, figures / f"aba_{task}_{family}.png", task, family)
    for name in ("savings", "savings_by_task", "loss", "transfer", "absolute", "memory"):
        tables[name].to_csv(output / f"{name}.csv", index=False)
    lines = [
        "# Recurrence: does the slow cognitive path remember transitions?", "",
        "Loss = reward of the unperturbed reference episode (Frozen, no change) minus achieved reward, same window.",
        "Savings = loss on first exposure − loss on re-exposure (positive = the recurrence is handled better).",
        "Transfer = loss on naive first exposure to B − loss on B after A (≈0 specific memory, <0 interference).", "",
        "## Savings", "", _markdown(tables["savings"]), "",
        "### By task", "", _markdown(tables["savings_by_task"]), "",
        "### Raw loss (first vs second phase)", "", _markdown(tables["loss"]), "",
        "## Specificity (A-wash-B)", "", _markdown(tables["transfer"]), "",
        "## Probe performance vs Frozen (and washout after-effect)", "", _markdown(tables["absolute"]), "",
        "## Context memory diagnostics", "",
        "recall_rate: the slot that ended the first A is active 150 steps into the re-exposure. "
        "recall_latency: median steps to reactivate it. b_separated: B was not absorbed into A's slot.", "",
        _markdown(tables["memory"]), "",
        "Figures: `figures/savings.png`, `figures/aba_*.png`.", "",
    ]
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
