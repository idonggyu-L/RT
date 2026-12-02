"""Select the DMC AdEx gate on validation seeds, never holdout seeds."""

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np


os.environ.setdefault("MUJOCO_GL", "disable")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuron_adaptation.dmc_transition import (  # noqa: E402
    DMCConfig,
    DMCModelBank,
    simulate_dmc_episode,
)


def main() -> None:
    checkpoint = json.loads(
        (ROOT / "results_dmc_transition" / "policy_checkpoint.json").read_text()
    )
    policies = {
        key: np.asarray(value, dtype=float)
        for key, value in checkpoint["policies"].items()
    }
    base = DMCConfig(horizon_steps=375, switch_steps=(250,))
    bank = DMCModelBank()
    posterior_columns = [
        "posterior_nominal",
        "posterior_long_heavy",
        "posterior_short_light",
        "posterior_reversed_actuator",
    ]
    rows = []
    for threshold in (0.35, 0.50, 0.70, 1.00):
        for tau_v in (0.8, 1.2, 2.0):
            for increment in (2.0, 4.0, 8.0):
                for event_stay in (0.80, 0.90):
                    config = replace(
                        base,
                        adex_threshold=threshold,
                        adex_tau_v_steps=tau_v,
                        adex_spike_increment=increment,
                        adex_event_stay_probability=event_stay,
                    )
                    detections = []
                    false_modes = []
                    events = []
                    for seed in range(8500, 8508):
                        transition = simulate_dmc_episode(
                            "DMC AdEx-HMM-RL",
                            "transition_only",
                            seed,
                            policies,
                            config,
                            bank=bank,
                        ).iloc[250:375]
                        posterior = transition["posterior_long_heavy"].to_numpy()
                        hits = np.flatnonzero(
                            np.convolve(
                                (posterior >= 0.8).astype(int),
                                np.ones(3, dtype=int),
                                "valid",
                            )
                            == 3
                        )
                        detections.append(float(hits[0]) if hits.size else 125.0)
                        impulse = simulate_dmc_episode(
                            "DMC AdEx-HMM-RL",
                            "impulse_only",
                            seed,
                            policies,
                            config,
                            bank=bank,
                        ).iloc[250:375]
                        inferred = np.argmax(
                            impulse[posterior_columns].to_numpy(), axis=1
                        )
                        false_modes.append(float(np.mean(inferred != 0)))
                        events.append(int(impulse["adex_event"].sum()))
                    score = (
                        np.mean(detections)
                        + 100.0 * np.mean(false_modes)
                        + 0.2 * np.mean(events)
                    )
                    rows.append(
                        {
                            "score": score,
                            "threshold": threshold,
                            "tau_v": tau_v,
                            "increment": increment,
                            "event_stay": event_stay,
                            "long_detection": np.mean(detections),
                            "impulse_false_mode": np.mean(false_modes),
                            "impulse_events": np.mean(events),
                        }
                    )
    rows.sort(key=lambda row: row["score"])
    for row in rows[:15]:
        print(row)


if __name__ == "__main__":
    main()
