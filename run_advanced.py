"""Run the multi-neuron advanced adaptation analysis."""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from neuron_adaptation.advanced import run_advanced  # noqa: E402


if __name__ == "__main__":
    run_advanced(ROOT)
