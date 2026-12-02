"""Run the four-task expert-free DMC transition benchmark."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from neuron_adaptation.dmc_four_task import run_four_task_benchmark

if __name__ == "__main__":
    run_four_task_benchmark(ROOT)
