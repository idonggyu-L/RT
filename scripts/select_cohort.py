"""Select a homogeneous multi-neuron cohort using sweep metadata only."""

from pathlib import Path

import pandas as pd
from allensdk.core.cell_types_cache import CellTypesCache


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cell_types"
OUTPUT = ROOT / "data" / "advanced_cohort.csv"
TARGET_OVERDRIVE_PA = 100.0
COHORT_SIZE = 20


def main() -> None:
    cache = CellTypesCache(manifest_file=str(DATA_DIR / "manifest.json"))
    cells = pd.read_json(DATA_DIR / "cells.json")
    candidates = cells.loc[
        (cells["line_name"] == "Sst-IRES-Cre")
        & (cells["structure__layer"] == "5")
        & (cells["structure__acronym"] == "VISp5")
        & (cells["tag__dendrite_type"] == "aspiny")
        & cells["ef__adaptation"].notna()
        & cells["ef__threshold_i_long_square"].notna()
    ].sort_values("ef__adaptation", ascending=False)

    selected = []
    for row in candidates.head(30).itertuples(index=False):
        cell_id = int(row.specimen__id)
        threshold = float(row.ef__threshold_i_long_square)
        sweeps = pd.DataFrame(cache.get_ephys_sweeps(cell_id))
        long_square = sweeps.loc[
            (sweeps["stimulus_name"] == "Long Square")
            & (sweeps["stimulus_absolute_amplitude"] > 0)
        ].copy()
        if long_square.empty:
            continue
        long_square["overdrive_pA"] = (
            long_square["stimulus_absolute_amplitude"] - threshold
        )
        index = (long_square["overdrive_pA"] - TARGET_OVERDRIVE_PA).abs().idxmin()
        sweep = long_square.loc[index]
        mismatch = abs(float(sweep.overdrive_pA) - TARGET_OVERDRIVE_PA)
        if mismatch > 15.0:
            continue
        selected.append(
            {
                "cell_id": cell_id,
                "sweep_number": int(sweep.sweep_number),
                "amplitude_pA": float(sweep.stimulus_absolute_amplitude),
                "threshold_pA": threshold,
                "overdrive_pA": float(sweep.overdrive_pA),
                "allen_adaptation": float(row.ef__adaptation),
                "allen_avg_firing_rate_Hz": float(row.ef__avg_firing_rate),
                "structure": row.structure__acronym,
                "line_name": row.line_name,
                "dendrite_type": row.tag__dendrite_type,
            }
        )
        if len(selected) >= COHORT_SIZE:
            break

    result = pd.DataFrame(selected)
    if len(result) < COHORT_SIZE:
        raise RuntimeError(f"Only {len(result)} eligible cells were found")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False)
    print(result.to_string(index=False))
    print(f"\nSaved {len(result)} cells to {OUTPUT}")


if __name__ == "__main__":
    main()
