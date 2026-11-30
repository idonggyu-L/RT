"""End-to-end Allen Cell Types adaptation-model comparison pipeline."""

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
from scipy.optimize import differential_evolution
from scipy.special import gammaln


@dataclass(frozen=True)
class Config:
    cell_id: int = 464212183
    bin_size_s: float = 0.05
    n_states: int = 3
    test_fraction: float = 0.2
    random_seed: int = 42
    simulation_dt_ms: float = 0.2
    capacitance_pf: float = 200.0
    refractory_ms: float = 2.0


def _poisson_likelihood(k: float, rates: np.ndarray) -> np.ndarray:
    safe_rates = np.maximum(np.asarray(rates, dtype=float), 1e-12)
    return np.exp(k * np.log(safe_rates) - safe_rates - gammaln(k + 1.0))


def preprocess(
    root: Path, config: Config
) -> tuple[pd.DataFrame, list[np.ndarray], object, object]:
    data_dir = root / "data" / "cell_types"
    data_dir.mkdir(parents=True, exist_ok=True)
    cache = CellTypesCache(manifest_file=str(data_dir / "manifest.json"))
    dataset = cache.get_ephys_data(config.cell_id)
    sweeps = pd.DataFrame(cache.get_ephys_sweeps(config.cell_id))
    long_sweeps = sweeps.loc[sweeps["stimulus_name"] == "Long Square"].copy()

    records: list[dict[str, float | int]] = []
    sequences: list[np.ndarray] = []
    raw_example = None
    for row in long_sweeps.itertuples(index=False):
        number = int(row.sweep_number)
        sweep = dataset.get_sweep(number)
        end = int(sweep["index_range"][1]) + 1
        current_pa = np.asarray(sweep["stimulus"][:end]) * 1e12
        voltage_mv = np.asarray(sweep["response"][:end]) * 1e3
        sampling_rate = float(sweep["sampling_rate"])
        time_s = np.arange(end) / sampling_rate
        start_s, duration_s, amplitude_pa, _, _ = get_square_stim_characteristics(
            current_pa, time_s
        )
        spike_times = np.asarray(dataset.get_spike_times(number))
        relative_spikes = spike_times[
            (spike_times >= start_s) & (spike_times < start_s + duration_s)
        ] - start_s
        n_bins = int(np.floor(duration_s / config.bin_size_s + 1e-8))
        bins = np.arange(n_bins + 1) * config.bin_size_s
        counts, _ = np.histogram(relative_spikes, bins=bins)
        baseline_mask = (time_s >= max(0.0, start_s - 0.2)) & (time_s < start_s)
        baseline_mv = float(np.median(voltage_mv[baseline_mask]))

        sequence_index = len(sequences)
        sequences.append(counts.astype(int))
        records.append(
            {
                "sequence_index": sequence_index,
                "sweep_number": number,
                "amplitude_pA": float(amplitude_pa),
                "duration_s": float(duration_s),
                "sampling_rate_Hz": sampling_rate,
                "baseline_voltage_mV": baseline_mv,
                "num_spikes": int(counts.sum()),
                "n_bins": n_bins,
            }
        )
        if raw_example is None and counts.sum() > 0:
            raw_example = {
                "time_s": time_s,
                "current_pA": current_pa,
                "voltage_mV": voltage_mv,
                "start_s": start_s,
                "duration_s": duration_s,
                "sweep_number": number,
            }

    frame = pd.DataFrame(records).sort_values(["amplitude_pA", "sweep_number"])
    return frame, sequences, raw_example, dataset


def _simulate_batch(
    amplitudes_pa: np.ndarray,
    n_bins: int,
    bin_size_s: float,
    e_l_mv: float,
    config: Config,
    params: np.ndarray,
    adex: bool,
    return_adaptation: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    amplitudes_pa = np.asarray(amplitudes_pa, dtype=float)
    n_sweeps = amplitudes_pa.size
    dt_ms = config.simulation_dt_ms
    duration_ms = n_bins * bin_size_s * 1000.0
    steps = int(round(duration_ms / dt_ms))
    bin_steps = int(round(bin_size_s * 1000.0 / dt_ms))

    if adex:
        g_l_ns, v_t_mv, delta_t_mv, v_reset_mv, a_ns, b_pa, tau_w_ms = params
    else:
        g_l_ns, v_t_mv, delta_t_mv, v_reset_mv = params
        a_ns, b_pa, tau_w_ms = 0.0, 0.0, 100.0

    v = np.full(n_sweeps, e_l_mv, dtype=float)
    w = np.zeros(n_sweeps, dtype=float)
    refractory_steps = int(round(config.refractory_ms / dt_ms))
    refractory = np.zeros(n_sweeps, dtype=int)
    counts = np.zeros((n_sweeps, n_bins), dtype=float)
    w_trace = np.zeros(steps, dtype=float) if return_adaptation else None

    for step in range(steps):
        active = refractory <= 0
        if np.any(active):
            exp_term = np.exp(np.clip((v[active] - v_t_mv) / delta_t_mv, -50, 12))
            dv = (
                -g_l_ns * (v[active] - e_l_mv)
                + g_l_ns * delta_t_mv * exp_term
                - w[active]
                + amplitudes_pa[active]
            ) / config.capacitance_pf
            v[active] += dt_ms * dv
            if adex:
                w[active] += dt_ms * (
                    a_ns * (v[active] - e_l_mv) - w[active]
                ) / tau_w_ms
        refractory[~active] -= 1

        spiked = v >= 0.0
        if np.any(spiked):
            bin_index = min(step // bin_steps, n_bins - 1)
            counts[spiked, bin_index] += 1.0
            v[spiked] = v_reset_mv
            w[spiked] += b_pa
            refractory[spiked] = refractory_steps
        if w_trace is not None:
            w_trace[step] = w[0]
    return counts, w_trace


def fit_eif(
    train_counts: np.ndarray,
    train_amplitudes: np.ndarray,
    e_l_mv: float,
    config: Config,
    loss: str = "mse",
) -> tuple[np.ndarray, float]:
    n_bins = train_counts.shape[1]

    def objective(params: np.ndarray) -> float:
        predicted, _ = _simulate_batch(
            train_amplitudes,
            n_bins,
            config.bin_size_s,
            e_l_mv,
            config,
            params,
            adex=False,
        )
        residual = predicted - train_counts
        if loss == "mse":
            return float(np.mean(residual**2))
        if loss == "pseudo_huber":
            return float(np.mean(np.sqrt(1.0 + residual**2) - 1.0))
        raise ValueError(f"Unknown fitting loss: {loss}")

    bounds = [
        (2.0, 30.0),
        (-62.0, -42.0),
        (0.75, 5.0),
        (e_l_mv - 10.0, e_l_mv + 8.0),
    ]
    result = differential_evolution(
        objective,
        bounds,
        seed=config.random_seed,
        maxiter=16,
        popsize=5,
        tol=0.02,
        polish=False,
        updating="immediate",
    )
    return result.x, float(result.fun)


def fit_adex(
    train_counts: np.ndarray,
    train_amplitudes: np.ndarray,
    e_l_mv: float,
    eif_params: np.ndarray,
    config: Config,
    loss: str = "mse",
    fit_threshold_shift: bool = False,
) -> tuple[np.ndarray, float]:
    n_bins = train_counts.shape[1]

    def objective(adaptation_params: np.ndarray) -> float:
        if fit_threshold_shift:
            threshold_shift_mv, a_ns, b_pa, tau_w_ms = adaptation_params
        else:
            threshold_shift_mv = 0.0
            a_ns, b_pa, tau_w_ms = adaptation_params
        base_params = eif_params.copy()
        base_params[1] += threshold_shift_mv
        params = np.concatenate([base_params, [a_ns, b_pa, tau_w_ms]])
        predicted, _ = _simulate_batch(
            train_amplitudes,
            n_bins,
            config.bin_size_s,
            e_l_mv,
            config,
            params,
            adex=True,
        )
        residual = predicted - train_counts
        if loss == "mse":
            return float(np.mean(residual**2))
        if loss == "pseudo_huber":
            return float(np.mean(np.sqrt(1.0 + residual**2) - 1.0))
        raise ValueError(f"Unknown fitting loss: {loss}")

    bounds = [(0.0, 12.0), (0.0, 120.0), (20.0, 500.0)]
    if fit_threshold_shift:
        bounds = [(-6.0, 6.0), *bounds]
    result = differential_evolution(
        objective,
        bounds,
        seed=config.random_seed + 1,
        maxiter=28 if fit_threshold_shift else 20,
        popsize=6,
        tol=0.02,
        polish=False,
        updating="immediate",
    )
    if fit_threshold_shift:
        threshold_shift_mv, a_ns, b_pa, tau_w_ms = result.x
    else:
        threshold_shift_mv = 0.0
        a_ns, b_pa, tau_w_ms = result.x
    fitted_base = eif_params.copy()
    fitted_base[1] += threshold_shift_mv
    full_params = np.concatenate([fitted_base, [a_ns, b_pa, tau_w_ms]])

    zero_adaptation = (
        np.array([0.0, 0.0, 0.0, 100.0])
        if fit_threshold_shift
        else np.array([0.0, 0.0, 100.0])
    )
    zero_loss = objective(zero_adaptation)
    if zero_loss < result.fun:
        full_params = np.concatenate([eif_params, [0.0, 0.0, 100.0]])
        return full_params, float(zero_loss)
    return full_params, float(result.fun)


def fit_hmm(train_sequences: list[np.ndarray], config: Config) -> PoissonHMM:
    observations = np.concatenate(train_sequences).reshape(-1, 1)
    lengths = [len(sequence) for sequence in train_sequences]
    positive = observations[observations > 0]
    middle = float(np.median(positive)) if positive.size else 0.5
    high = float(np.percentile(observations, 90))
    lambdas = np.array([[0.05], [max(0.5, middle)], [max(1.0, high)]])
    model = PoissonHMM(
        n_components=config.n_states,
        n_iter=250,
        tol=1e-5,
        random_state=config.random_seed,
        init_params="",
        params="stl",
    )
    model.startprob_ = np.full(config.n_states, 1.0 / config.n_states)
    model.transmat_ = np.full(
        (config.n_states, config.n_states), 0.08 / (config.n_states - 1)
    )
    np.fill_diagonal(model.transmat_, 0.92)
    model.lambdas_ = lambdas
    model.fit(observations, lengths)
    return model


def hmm_predict_sequence(
    model: PoissonHMM, sequence: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rates = model.lambdas_.reshape(-1)
    state_prior = model.startprob_.copy()
    predictions = np.zeros(len(sequence), dtype=float)
    for index, observation in enumerate(sequence):
        predictions[index] = state_prior @ rates
        filtered = state_prior * _poisson_likelihood(float(observation), rates)
        normalizer = filtered.sum()
        filtered = filtered / normalizer if normalizer > 0 else state_prior
        state_prior = filtered @ model.transmat_
    x = sequence.reshape(-1, 1)
    states = model.predict(x)
    posterior = model.predict_proba(x)
    return predictions, states, posterior


def _adaptation_ratio(values: np.ndarray) -> float:
    width = max(1, values.shape[-1] // 4)
    early = float(np.mean(values[..., :width]))
    late = float(np.mean(values[..., -width:]))
    return late / max(early, 0.1)


def score_model(name: str, actual: np.ndarray, predicted: np.ndarray, bin_size: float) -> dict:
    ratio_errors = [
        abs(_adaptation_ratio(a) - _adaptation_ratio(p))
        for a, p in zip(actual, predicted)
    ]
    return {
        "model": name,
        "spike_count_MAE": float(np.mean(np.abs(predicted - actual))),
        "firing_rate_RMSE_Hz": float(
            np.sqrt(np.mean(((predicted - actual) / bin_size) ** 2))
        ),
        "adaptation_ratio_error": float(np.mean(ratio_errors)),
    }


def save_figures(
    output_dir: Path,
    raw_example: dict,
    test_rows: pd.DataFrame,
    actual: np.ndarray,
    predictions: dict[str, np.ndarray],
    hmm_details: list[tuple[np.ndarray, np.ndarray]],
    hmm: PoissonHMM,
    adex_params: np.ndarray,
    e_l_mv: float,
    config: Config,
) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    stride = max(1, len(raw_example["time_s"]) // 20000)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(raw_example["time_s"][::stride], raw_example["current_pA"][::stride])
    axes[0].set_ylabel("Current (pA)")
    axes[1].plot(raw_example["time_s"][::stride], raw_example["voltage_mV"][::stride])
    axes[1].set_ylabel("Voltage (mV)")
    axes[1].set_xlabel("Time (s)")
    fig.suptitle(f"Allen cell {config.cell_id}, sweep {raw_example['sweep_number']}")
    fig.tight_layout()
    fig.savefig(figure_dir / "01_raw_long_square.png", dpi=160)
    plt.close(fig)

    time = np.arange(actual.shape[1]) * config.bin_size_s
    fig, axes = plt.subplots(len(actual), 1, figsize=(11, 4 * len(actual)), squeeze=False)
    for index, axis in enumerate(axes[:, 0]):
        axis.step(time, actual[index], where="post", color="black", label="Observed")
        for name, predicted in predictions.items():
            axis.plot(time, predicted[index], marker="o", ms=3, label=name)
        row = test_rows.iloc[index]
        axis.set_title(
            f"Test sweep {int(row.sweep_number)} ({row.amplitude_pA:.0f} pA)"
        )
        axis.set_ylabel("Spikes / 50 ms")
        axis.legend(ncol=4)
    axes[-1, 0].set_xlabel("Time after stimulus onset (s)")
    fig.tight_layout()
    fig.savefig(figure_dir / "02_test_predictions.png", dpi=160)
    plt.close(fig)

    states, posterior = hmm_details[0]
    order = np.argsort(hmm.lambdas_.reshape(-1))
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axes[0].bar(time, actual[0], width=config.bin_size_s * 0.85, align="edge")
    axes[0].set_ylabel("Spike count")
    axes[1].step(time, states, where="post")
    axes[1].set_ylabel("Viterbi state")
    for state in order:
        axes[2].plot(
            time,
            posterior[:, state],
            label=f"state {state} (lambda={hmm.lambdas_[state, 0]:.2f})",
        )
    axes[2].set_ylabel("Posterior")
    axes[2].set_xlabel("Time after stimulus onset (s)")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "03_hmm_states.png", dpi=160)
    plt.close(fig)

    first_amplitude = np.array([float(test_rows.iloc[0].amplitude_pA)])
    _, w_trace = _simulate_batch(
        first_amplitude,
        actual.shape[1],
        config.bin_size_s,
        e_l_mv,
        config,
        adex_params,
        adex=True,
        return_adaptation=True,
    )
    w_time = np.arange(len(w_trace)) * config.simulation_dt_ms / 1000.0
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(w_time, w_trace)
    axes[0].set_ylabel("AdEx w (pA)")
    for state in order:
        axes[1].plot(time, posterior[:, state], label=f"HMM state {state}")
    axes[1].set_ylabel("State posterior")
    axes[1].set_xlabel("Time after stimulus onset (s)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "04_adaptation_dynamics.png", dpi=160)
    plt.close(fig)


def run(root: Path, config: Config = Config()) -> None:
    output_dir = root / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    sweep_frame, sequences, raw_example, _ = preprocess(root, config)
    sweep_frame.to_csv(output_dir / "all_long_square_sweeps.csv", index=False)

    eligible = sweep_frame.loc[
        (sweep_frame["amplitude_pA"] > 0) & (sweep_frame["num_spikes"] > 0)
    ].copy()
    if len(eligible) < 5:
        raise RuntimeError("At least five spiking Long Square sweeps are required.")
    lengths = eligible["n_bins"].value_counts()
    common_length = int(lengths.index[0])
    eligible = eligible.loc[eligible["n_bins"] == common_length].reset_index(drop=True)

    rng = np.random.default_rng(config.random_seed)
    shuffled = rng.permutation(len(eligible))
    n_test = max(1, int(np.ceil(len(eligible) * config.test_fraction)))
    test_positions = np.sort(shuffled[:n_test])
    train_positions = np.sort(shuffled[n_test:])
    train_rows = eligible.iloc[train_positions].reset_index(drop=True)
    test_rows = eligible.iloc[test_positions].reset_index(drop=True)
    train_sequences = [sequences[int(i)] for i in train_rows["sequence_index"]]
    test_sequences = [sequences[int(i)] for i in test_rows["sequence_index"]]
    train_counts = np.stack(train_sequences).astype(float)
    test_counts = np.stack(test_sequences).astype(float)
    train_amplitudes = train_rows["amplitude_pA"].to_numpy(float)
    test_amplitudes = test_rows["amplitude_pA"].to_numpy(float)
    e_l_mv = float(train_rows["baseline_voltage_mV"].median())

    split_frame = eligible.copy()
    split_frame["split"] = "train"
    split_frame.loc[test_positions, "split"] = "test"
    split_frame.to_csv(output_dir / "model_sweeps.csv", index=False)

    eif_params, eif_train_mse = fit_eif(
        train_counts, train_amplitudes, e_l_mv, config
    )
    adex_params, adex_train_mse = fit_adex(
        train_counts, train_amplitudes, e_l_mv, eif_params, config
    )
    hmm = fit_hmm(train_sequences, config)

    eif_predictions, _ = _simulate_batch(
        test_amplitudes,
        common_length,
        config.bin_size_s,
        e_l_mv,
        config,
        eif_params,
        adex=False,
    )
    adex_predictions, _ = _simulate_batch(
        test_amplitudes,
        common_length,
        config.bin_size_s,
        e_l_mv,
        config,
        adex_params,
        adex=True,
    )
    hmm_predictions = []
    hmm_details = []
    for sequence in test_sequences:
        predicted, states, posterior = hmm_predict_sequence(hmm, sequence)
        hmm_predictions.append(predicted)
        hmm_details.append((states, posterior))
    hmm_predictions_array = np.stack(hmm_predictions)

    prediction_map = {
        "EIF": eif_predictions,
        "AdEx": adex_predictions,
        "Poisson HMM": hmm_predictions_array,
    }
    metrics = pd.DataFrame(
        [
            score_model(name, test_counts, predicted, config.bin_size_s)
            for name, predicted in prediction_map.items()
        ]
    )
    metrics.to_csv(output_dir / "metrics.csv", index=False)

    prediction_records = []
    for sweep_index, row in test_rows.iterrows():
        for bin_index in range(common_length):
            record = {
                "sweep_number": int(row.sweep_number),
                "amplitude_pA": float(row.amplitude_pA),
                "bin_index": bin_index,
                "time_s": bin_index * config.bin_size_s,
                "observed": test_counts[sweep_index, bin_index],
            }
            for name, predicted in prediction_map.items():
                record[name] = predicted[sweep_index, bin_index]
            prediction_records.append(record)
    pd.DataFrame(prediction_records).to_csv(output_dir / "test_predictions.csv", index=False)

    parameters = {
        "config": asdict(config),
        "resting_potential_mV": e_l_mv,
        "EIF": {
            "g_L_nS": eif_params[0],
            "V_T_mV": eif_params[1],
            "Delta_T_mV": eif_params[2],
            "V_reset_mV": eif_params[3],
            "train_MSE": eif_train_mse,
        },
        "AdEx": {
            "g_L_nS": adex_params[0],
            "V_T_mV": adex_params[1],
            "Delta_T_mV": adex_params[2],
            "V_reset_mV": adex_params[3],
            "a_nS": adex_params[4],
            "b_pA": adex_params[5],
            "tau_w_ms": adex_params[6],
            "train_MSE": adex_train_mse,
        },
        "HMM": {
            "startprob": hmm.startprob_,
            "transmat": hmm.transmat_,
            "lambdas_spikes_per_bin": hmm.lambdas_.reshape(-1),
            "converged": bool(hmm.monitor_.converged),
            "iterations": int(hmm.monitor_.iter),
        },
    }
    with (output_dir / "model_parameters.json").open("w", encoding="utf-8") as stream:
        json.dump(
            parameters,
            stream,
            ensure_ascii=False,
            indent=2,
            default=lambda value: value.tolist()
            if isinstance(value, np.ndarray)
            else float(value),
        )

    save_figures(
        output_dir,
        raw_example,
        test_rows,
        test_counts,
        prediction_map,
        hmm_details,
        hmm,
        adex_params,
        e_l_mv,
        config,
    )
    print("\nTrain sweeps")
    print(train_rows[["sweep_number", "amplitude_pA", "num_spikes"]].to_string(index=False))
    print("\nTest sweeps")
    print(test_rows[["sweep_number", "amplitude_pA", "num_spikes"]].to_string(index=False))
    print("\nMetrics")
    print(metrics.to_string(index=False))
    print(f"\nResults written to {output_dir}")
