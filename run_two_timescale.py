"""Run the two-timescale (neural AdEx + cognitive arbitration) ablation study.

    python run_two_timescale.py            # full experiment
    python run_two_timescale.py --quick    # smoke test (1 seed, short durations)
    python run_two_timescale.py --report   # rebuild figures/SUMMARY from saved results
    python run_two_timescale.py --recurrence          # memory / savings experiment
    python run_two_timescale.py --recurrence --report # rebuild its report
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from neuron_adaptation.two_timescale import (
    ExperimentConfig, RecurrenceConfig, run_experiment, run_recurrence_experiment,
)
from neuron_adaptation.two_timescale_report import write_recurrence_report, write_report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--recurrence", action="store_true")
    parser.add_argument("--processes", type=int, default=10)
    args = parser.parse_args()
    if args.recurrence and args.report:
        write_recurrence_report(ROOT / "results_two_timescale" / "recurrence", RecurrenceConfig())
    elif args.recurrence:
        config = RecurrenceConfig(seeds=(14100,)) if args.quick else RecurrenceConfig()
        print(run_recurrence_experiment(ROOT, config, args.processes))
    elif args.report:
        write_report(ROOT / "results_two_timescale", ExperimentConfig())
    elif args.quick:
        config = ExperimentConfig(seeds=(14100, 14101), durations=(30, 300, 1500), exposure_steps=1500,
                                  washout_steps=600, reexposure_steps=300)
        print(run_experiment(ROOT, config, args.processes))
    else:
        print(run_experiment(ROOT, ExperimentConfig(), args.processes))
