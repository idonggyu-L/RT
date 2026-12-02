"""Run the non-stationary CartPole online-adaptation benchmark."""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from neuron_adaptation.cartpole import run_cartpole  # noqa: E402


if __name__ == "__main__":
    run_cartpole(ROOT)

