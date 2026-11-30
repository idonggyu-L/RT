"""Multi-neuron, current-normalized adaptation analysis."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from allensdk.core.cell_types_cache import CellTypesCache
from allensdk.ephys.extract_cell_features import get_square_stim_characteristics
from hmmlearn.hmm import PoissonHMM
from scipy.stats import spearmanr

from .pipeline import (
    Config,
    _simulate_batch,
    fit_adex,
    fit_eif,
    hmm_predict_sequence,
)


@dataclass(frozen=True)
class AdvancedConfig:
    bin_size_s: float = 0.05
    test_fraction: float = 0.25
    random_seed: int = 42
    hmm_min_states: int = 2
    hmm_max_states: int = 5
    hmm_restarts: int = 4
    bootstrap_samples: int = 2000
    target_overdrive_pA: float = 100.0


def _base_config(config: AdvancedConfig, n_states: int = 3) -> Config:
    return Config(
        bin_size_s=config.bin_size_s,
        n_states=n_states,
        test_fraction=config.test_fraction,
        random_seed=config.random_seed,
    )


def preprocess_cohort(
    root: Path, config: AdvancedConfig
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    cohort = pd.read_csv(root / "data" / "advanced_cohort.csv")
    cache = CellTypesCache(
        manifest_file=str(root / "data" / "cell_types" / "manifest.json")
    )
    records = []
    sequences = []
    for row in cohort.itertuples(index=False):
        dataset = cache.get_ephys_data(int(row.cell_id))
        sweep = dataset.get_sweep(int(row.sweep_number))
        end = int(sweep["index_range"][1]) + 1
        current_pa = np.asarray(sweep["stimulus"][:end]) * 1e12
        voltage_mv = np.asarray(sweep["response"][:end]) * 1e3
        sampling_rate = float(sweep["sampling_rate"])
        time_s = np.arange(end) / sampling_rate
        start_s, duration_s, amplitude_pa, _, _ = get_square_stim_characteristics(
            current_pa, time_s
        )
        spike_times = np.asarray(dataset.get_spike_times(int(row.sweep_number)))
        relative_spikes = spike_times[
            (spike_times >= start_s) & (spike_times < start_s + duration_s)
        ] - start_s
        n_bins = int(np.floor(duration_s / config.bin_size_s + 1e-8))
        counts, _ = np.histogram(
            relative_spikes, bins=np.arange(n_bins + 1) * config.bin_size_s
        )
        baseline_mask = (time_s >= max(0.0, start_s - 0.2)) & (time_s < start_s)
        baseline_mv = float(np.median(voltage_mv[baseline_mask]))
        measured_overdrive = float(amplitude_pa - row.threshold_pA)
        sequences.append(counts.astype(int))
        records.append(
            {
                **row._asdict(),
                "measured_amplitude_pA": float(amplitude_pa),
                "measured_overdrive_pA": measured_overdrive,
                "duration_s": float(duration_s),
                "sampling_rate_Hz": sampling_rate,
                "baseline_voltage_mV": baseline_mv,
                "num_spikes": int(counts.sum()),
                "n_bins": n_bins,
                "early_rate_Hz": float(
                    counts[: max(1, n_bins // 4)].mean() / config.bin_size_s
                ),
                "late_rate_Hz": float(
                    counts[-max(1, n_bins // 4) :].mean() / config.bin_size_s
                ),
            }
        )
        print(
            f"loaded cell={int(row.cell_id)} sweep={int(row.sweep_number)} "
            f"spikes={int(counts.sum())} overdrive={measured_overdrive:.1f} pA"
        )
    return pd.DataFrame(records), sequences


def stratified_neuron_split(
    frame: pd.DataFrame, config: AdvancedConfig
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(config.random_seed)
    n_test = max(3, int(np.ceil(len(frame) * config.test_fraction)))
    strata = pd.qcut(
        frame["allen_adaptation"].rank(method="first"),
        q=n_test,
        labels=False,
    ).to_numpy()
    test_indices = []
    for stratum in range(n_test):
        members = np.flatnonzero(strata == stratum)
        test_indices.append(int(rng.choice(members)))
    test = np.sort(np.asarray(test_indices, dtype=int))
    train = np.setdiff1d(np.arange(len(frame)), test)
    return train, test


def _initialize_hmm(
    observations: np.ndarray, n_states: int, seed: int
) -> PoissonHMM:
    rng = np.random.default_rng(seed)
    quantiles = np.linspace(0.1, 0.9, n_states)
    rates = np.quantile(observations.reshape(-1), quantiles).astype(float)
    rates = np.maximum(rates + rng.uniform(0.01, 0.08, n_states), 0.03)
    rates = np.maximum.accumulate(rates + np.arange(n_states) * 0.02)
    transition = np.full((n_states, n_states), 0.15 / (n_states - 1))
    np.fill_diagonal(transition, 0.85)
    model = PoissonHMM(
        n_components=n_states,
        n_iter=400,
        tol=1e-6,
        random_state=seed,
        init_params="",
        params="stl",
    )
    model.startprob_ = np.full(n_states, 1.0 / n_states)
    model.transmat_ = transition
    model.lambdas_ = rates.reshape(-1, 1)
    return model


def select_hmm(
    train_sequences: list[np.ndarray], config: AdvancedConfig
) -> tuple[PoissonHMM, pd.DataFrame]:
    x = np.concatenate(train_sequences).reshape(-1, 1)
    lengths = [len(sequence) for sequence in train_sequences]
    rows = []
    best_by_bic: tuple[float, PoissonHMM] | None = None
    for n_states in range(config.hmm_min_states, config.hmm_max_states + 1):
        best_model = None
        best_log_likelihood = -np.inf
        for restart in range(config.hmm_restarts):
            seed = config.random_seed + 100 * n_states + restart
            model = _initialize_hmm(x, n_states, seed)
            model.fit(x, lengths)
            log_likelihood = float(model.score(x, lengths))
            if log_likelihood > best_log_likelihood:
                best_log_likelihood = log_likelihood
                best_model = model
        parameter_count = n_states**2 + n_states - 1
        aic = 2 * parameter_count - 2 * best_log_likelihood
        bic = np.log(len(x)) * parameter_count - 2 * best_log_likelihood
        rows.append(
            {
                "n_states": n_states,
                "log_likelihood": best_log_likelihood,
                "n_parameters": parameter_count,
                "AIC": aic,
                "BIC": bic,
                "converged": bool(best_model.monitor_.converged),
            }
        )
        if best_by_bic is None or bic < best_by_bic[0]:
            best_by_bic = (bic, best_model)
    return best_by_bic[1], pd.DataFrame(rows)


def per_neuron_metrics(
    rows: pd.DataFrame,
    actual: np.ndarray,
    predictions: dict[str, np.ndarray],
    bin_size_s: float,
) -> pd.DataFrame:
    output = []
    width = max(1, actual.shape[1] // 4)
    for model_name, predicted in predictions.items():
        for index, row in rows.reset_index(drop=True).iterrows():
            actual_ratio = actual[index, -width:].mean() / max(
                actual[index, :width].mean(), 0.1
            )
            predicted_ratio = predicted[index, -width:].mean() / max(
                predicted[index, :width].mean(), 0.1
            )
            output.append(
                {
                    "model": model_name,
                    "cell_id": int(row.cell_id),
                    "spike_count_MAE": float(
                        np.mean(np.abs(predicted[index] - actual[index]))
                    ),
                    "firing_rate_RMSE_Hz": float(
                        np.sqrt(
                            np.mean(
                                ((predicted[index] - actual[index]) / bin_size_s) ** 2
                            )
                        )
                    ),
                    "adaptation_ratio_error": float(
                        abs(predicted_ratio - actual_ratio)
                    ),
                }
            )
    return pd.DataFrame(output)


def bootstrap_metrics(
    per_cell: pd.DataFrame, config: AdvancedConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(config.random_seed + 900)
    metric_names = [
        "spike_count_MAE",
        "firing_rate_RMSE_Hz",
        "adaptation_ratio_error",
    ]
    cell_ids = np.sort(per_cell["cell_id"].unique())
    summary_rows = []
    comparison_rows = []
    bootstrap_values: dict[tuple[str, str], np.ndarray] = {}
    for model in per_cell["model"].unique():
        model_frame = per_cell.loc[per_cell["model"] == model].set_index("cell_id")
        for metric in metric_names:
            values = model_frame.loc[cell_ids, metric].to_numpy()
            samples = np.empty(config.bootstrap_samples)
            for sample_index in range(config.bootstrap_samples):
                draw = rng.integers(0, len(values), size=len(values))
                samples[sample_index] = values[draw].mean()
            bootstrap_values[(model, metric)] = samples
            summary_rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "mean": float(values.mean()),
                    "ci_2.5": float(np.percentile(samples, 2.5)),
                    "ci_97.5": float(np.percentile(samples, 97.5)),
                }
            )

    eif = per_cell.loc[per_cell["model"] == "EIF"].set_index("cell_id")
    for model in [name for name in per_cell["model"].unique() if name != "EIF"]:
        candidate = per_cell.loc[per_cell["model"] == model].set_index("cell_id")
        for metric in metric_names:
            improvements = (
                eif.loc[cell_ids, metric] - candidate.loc[cell_ids, metric]
            ).to_numpy()
            samples = np.empty(config.bootstrap_samples)
            for sample_index in range(config.bootstrap_samples):
                draw = rng.integers(0, len(improvements), size=len(improvements))
                samples[sample_index] = improvements[draw].mean()
            comparison_rows.append(
                {
                    "model_vs_EIF": model,
                    "metric": metric,
                    "mean_improvement": float(improvements.mean()),
                    "ci_2.5": float(np.percentile(samples, 2.5)),
                    "ci_97.5": float(np.percentile(samples, 97.5)),
                    "probability_better_than_EIF": float(np.mean(samples > 0)),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(comparison_rows)


def infer_adaptation_relationship(
    frame: pd.DataFrame,
    sequences: list[np.ndarray],
    hmm: PoissonHMM,
    config: AdvancedConfig,
) -> tuple[pd.DataFrame, dict]:
    rows = []
    rates = hmm.lambdas_.reshape(-1)
    for metadata, sequence in zip(frame.itertuples(index=False), sequences):
        posterior = hmm.predict_proba(sequence.reshape(-1, 1))
        inferred_rate = posterior @ rates
        width = max(1, len(sequence) // 4)
        inferred_drop = float(
            1.0
            - inferred_rate[-width:].mean() / max(inferred_rate[:width].mean(), 0.1)
        )
        observed_drop = float(
            1.0
            - sequence[-width:].mean() / max(sequence[:width].mean(), 0.1)
        )
        rows.append(
            {
                "cell_id": int(metadata.cell_id),
                "allen_adaptation": float(metadata.allen_adaptation),
                "observed_rate_drop": observed_drop,
                "hmm_inferred_rate_drop": inferred_drop,
            }
        )
    relationship = pd.DataFrame(rows)
    observed_corr = spearmanr(
        relationship["allen_adaptation"], relationship["observed_rate_drop"]
    )
    hmm_corr = spearmanr(
        relationship["allen_adaptation"], relationship["hmm_inferred_rate_drop"]
    )
    statistics = {
        "observed_vs_allen_spearman_r": float(observed_corr.statistic),
        "observed_vs_allen_p": float(observed_corr.pvalue),
        "hmm_vs_allen_spearman_r": float(hmm_corr.statistic),
        "hmm_vs_allen_p": float(hmm_corr.pvalue),
    }
    return relationship, statistics


def save_advanced_figures(
    output: Path,
    frame: pd.DataFrame,
    sequences: list[np.ndarray],
    test_rows: pd.DataFrame,
    test_actual: np.ndarray,
    predictions: dict[str, np.ndarray],
    hmm: PoissonHMM,
    selection: pd.DataFrame,
    relationship: pd.DataFrame,
    adex_params: np.ndarray,
    effective_currents: np.ndarray,
    e_l_mv: float,
    config: AdvancedConfig,
) -> None:
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    time = np.arange(test_actual.shape[1]) * config.bin_size_s

    order = np.argsort(frame["allen_adaptation"].to_numpy())[::-1]
    matrix = np.stack(sequences)[order]
    fig, ax = plt.subplots(figsize=(11, 6))
    image = ax.imshow(matrix, aspect="auto", cmap="viridis", interpolation="nearest")
    ax.set_xlabel("50 ms bin")
    ax.set_ylabel("Neuron (sorted by Allen adaptation)")
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(frame.iloc[order]["cell_id"].astype(str), fontsize=8)
    fig.colorbar(image, ax=ax, label="Spike count")
    fig.tight_layout()
    fig.savefig(figures / "01_cohort_spike_counts.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(selection["n_states"], selection["BIC"], "o-", label="BIC")
    ax.plot(selection["n_states"], selection["AIC"], "s--", label="AIC")
    ax.axvline(hmm.n_components, color="black", ls=":", label="selected")
    ax.set_xlabel("Number of hidden states")
    ax.set_ylabel("Information criterion")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "02_hmm_model_selection.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    actual_mean = test_actual.mean(axis=0)
    actual_sem = test_actual.std(axis=0, ddof=1) / np.sqrt(len(test_actual))
    ax.fill_between(time, actual_mean - actual_sem, actual_mean + actual_sem, alpha=0.18)
    ax.plot(time, actual_mean, color="black", lw=2.5, label="Observed mean")
    for name, predicted in predictions.items():
        ax.plot(time, predicted.mean(axis=0), marker="o", ms=3, label=name)
    ax.set_xlabel("Time after stimulus onset (s)")
    ax.set_ylabel("Spikes / 50 ms")
    ax.legend(ncol=4)
    fig.tight_layout()
    fig.savefig(figures / "03_population_test_predictions.png", dpi=170)
    plt.close(fig)

    posteriors = np.stack(
        [hmm.predict_proba(sequence.reshape(-1, 1)) for sequence in sequences]
    )
    mean_posterior = posteriors.mean(axis=0)
    rates = hmm.lambdas_.reshape(-1)
    state_order = np.argsort(rates)
    _, w_trace = _simulate_batch(
        effective_currents[:1],
        test_actual.shape[1],
        config.bin_size_s,
        e_l_mv,
        _base_config(config, hmm.n_components),
        adex_params,
        adex=True,
        return_adaptation=True,
    )
    w_time = np.arange(len(w_trace)) * _base_config(config).simulation_dt_ms / 1000
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(w_time, w_trace, color="tab:red")
    axes[0].set_ylabel("AdEx w (pA)")
    for state in state_order:
        axes[1].plot(
            time,
            mean_posterior[:, state],
            label=f"state {state}, lambda={rates[state]:.2f}",
        )
    axes[1].set_ylabel("Mean posterior")
    axes[1].set_xlabel("Time after stimulus onset (s)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figures / "04_population_adaptation_dynamics.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(
        relationship["allen_adaptation"], relationship["observed_rate_drop"]
    )
    axes[0].set_xlabel("Allen adaptation feature")
    axes[0].set_ylabel("Observed early-to-late rate drop")
    axes[1].scatter(
        relationship["allen_adaptation"], relationship["hmm_inferred_rate_drop"]
    )
    axes[1].set_xlabel("Allen adaptation feature")
    axes[1].set_ylabel("HMM-inferred rate drop")
    fig.tight_layout()
    fig.savefig(figures / "05_adaptation_correlation.png", dpi=170)
    plt.close(fig)


def run_advanced(root: Path, config: AdvancedConfig = AdvancedConfig()) -> None:
    output = root / "results_advanced"
    output.mkdir(parents=True, exist_ok=True)
    frame, sequences = preprocess_cohort(root, config)
    common_bins = int(frame["n_bins"].mode().iloc[0])
    keep = (frame["n_bins"] == common_bins) & (frame["num_spikes"] > 0)
    frame = frame.loc[keep].reset_index(drop=True)
    sequences = [sequence for sequence, selected in zip(sequences, keep) if selected]
    if len(frame) < 9:
        raise RuntimeError("At least nine usable neurons are required")
    frame.to_csv(output / "cohort_preprocessed.csv", index=False)

    train_indices, test_indices = stratified_neuron_split(frame, config)
    frame["split"] = "train"
    frame.loc[test_indices, "split"] = "test"
    frame.to_csv(output / "cohort_split.csv", index=False)
    train_rows = frame.iloc[train_indices].reset_index(drop=True)
    test_rows = frame.iloc[test_indices].reset_index(drop=True)
    train_sequences = [sequences[index] for index in train_indices]
    test_sequences = [sequences[index] for index in test_indices]
    train_counts = np.stack(train_sequences).astype(float)
    test_counts = np.stack(test_sequences).astype(float)

    reference_threshold = float(train_rows["threshold_pA"].median())
    train_currents = reference_threshold + train_rows["measured_overdrive_pA"].to_numpy()
    test_currents = reference_threshold + test_rows["measured_overdrive_pA"].to_numpy()
    all_effective_currents = reference_threshold + frame["measured_overdrive_pA"].to_numpy()
    e_l_mv = float(train_rows["baseline_voltage_mV"].median())
    base = _base_config(config)
    eif_params, eif_loss = fit_eif(
        train_counts,
        train_currents,
        e_l_mv,
        base,
        loss="pseudo_huber",
    )
    adex_params, adex_loss = fit_adex(
        train_counts,
        train_currents,
        e_l_mv,
        eif_params,
        base,
        loss="pseudo_huber",
        fit_threshold_shift=True,
    )
    hmm, selection = select_hmm(train_sequences, config)
    selection.to_csv(output / "hmm_model_selection.csv", index=False)

    eif_predictions, _ = _simulate_batch(
        test_currents,
        common_bins,
        config.bin_size_s,
        e_l_mv,
        base,
        eif_params,
        adex=False,
    )
    adex_predictions, _ = _simulate_batch(
        test_currents,
        common_bins,
        config.bin_size_s,
        e_l_mv,
        base,
        adex_params,
        adex=True,
    )
    hmm_predictions = np.stack(
        [hmm_predict_sequence(hmm, sequence)[0] for sequence in test_sequences]
    )
    predictions = {
        "EIF": eif_predictions,
        "AdEx": adex_predictions,
        f"Poisson HMM ({hmm.n_components} states)": hmm_predictions,
    }

    prediction_rows = []
    for neuron_index, row in test_rows.iterrows():
        for bin_index in range(common_bins):
            record = {
                "cell_id": int(row.cell_id),
                "bin_index": bin_index,
                "time_s": bin_index * config.bin_size_s,
                "observed": test_counts[neuron_index, bin_index],
            }
            for model_name, predicted in predictions.items():
                record[model_name] = predicted[neuron_index, bin_index]
            prediction_rows.append(record)
    pd.DataFrame(prediction_rows).to_csv(
        output / "advanced_test_predictions.csv", index=False
    )

    metrics_by_cell = per_neuron_metrics(
        test_rows, test_counts, predictions, config.bin_size_s
    )
    metrics_by_cell.to_csv(output / "metrics_by_neuron.csv", index=False)
    bootstrap, comparisons = bootstrap_metrics(metrics_by_cell, config)
    bootstrap.to_csv(output / "bootstrap_metrics.csv", index=False)
    comparisons.to_csv(output / "comparisons_vs_eif.csv", index=False)

    relationship, correlation = infer_adaptation_relationship(
        frame, sequences, hmm, config
    )
    relationship.to_csv(output / "adaptation_relationship.csv", index=False)

    parameters = {
        "config": asdict(config),
        "n_neurons": len(frame),
        "train_neurons": train_rows["cell_id"].astype(int).tolist(),
        "test_neurons": test_rows["cell_id"].astype(int).tolist(),
        "reference_threshold_pA": reference_threshold,
        "resting_potential_mV": e_l_mv,
        "EIF": {
            "parameters": eif_params,
            "train_pseudo_huber_loss": eif_loss,
        },
        "AdEx": {
            "parameters": adex_params,
            "train_pseudo_huber_loss": adex_loss,
        },
        "HMM": {
            "n_states": hmm.n_components,
            "startprob": hmm.startprob_,
            "transmat": hmm.transmat_,
            "lambdas_spikes_per_bin": hmm.lambdas_.reshape(-1),
        },
        "adaptation_correlations": correlation,
    }
    with (output / "advanced_model_parameters.json").open("w", encoding="utf-8") as stream:
        json.dump(
            parameters,
            stream,
            indent=2,
            default=lambda value: value.tolist()
            if isinstance(value, np.ndarray)
            else float(value),
        )

    save_advanced_figures(
        output,
        frame,
        sequences,
        test_rows,
        test_counts,
        predictions,
        hmm,
        selection,
        relationship,
        adex_params,
        all_effective_currents,
        e_l_mv,
        config,
    )
    print("\nCohort split")
    print(frame[["cell_id", "allen_adaptation", "num_spikes", "split"]].to_string(index=False))
    print("\nHMM model selection")
    print(selection.to_string(index=False))
    print("\nBootstrap metrics")
    print(bootstrap.to_string(index=False))
    print("\nPaired comparisons versus EIF (positive means improvement)")
    print(comparisons.to_string(index=False))
    print("\nAdaptation correlations")
    print(json.dumps(correlation, indent=2))
    print(f"\nAdvanced results written to {output}")
