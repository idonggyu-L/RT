"""Download and summarize Long Square sweeps for the AllenSDK example cell."""

from pathlib import Path

import pandas as pd
from allensdk.api.queries.cell_types_api import CellTypesApi
from allensdk.core.cell_types_cache import CellTypesCache


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cell_types"
CELL_ID = 464212183


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ctc = CellTypesCache(manifest_file=str(DATA_DIR / "manifest.json"))
    cells = ctc.get_cells(species=[CellTypesApi.MOUSE])
    print(f"mouse_cells={len(cells)}")

    dataset = ctc.get_ephys_data(CELL_ID)
    sweeps = pd.DataFrame(ctc.get_ephys_sweeps(CELL_ID))
    long_sweeps = sweeps.loc[sweeps["stimulus_name"] == "Long Square"].copy()

    rows = []
    for row in long_sweeps.itertuples(index=False):
        sweep_number = int(row.sweep_number)
        spike_times = dataset.get_spike_times(sweep_number)
        rows.append(
            {
                "sweep_number": sweep_number,
                "stimulus_absolute_amplitude": row.stimulus_absolute_amplitude,
                "stimulus_relative_amplitude": row.stimulus_relative_amplitude,
                "num_spikes": len(spike_times),
            }
        )

    summary = pd.DataFrame(rows).sort_values(
        ["stimulus_absolute_amplitude", "sweep_number"]
    )
    print(f"long_square_sweeps={len(summary)}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
