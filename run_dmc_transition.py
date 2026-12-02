"""Run the DMC CartPole abrupt transition-shift benchmark."""

import os
import sys
from pathlib import Path


os.environ.setdefault("MUJOCO_GL", "disable")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from neuron_adaptation.dmc_transition import run_dmc_transition  # noqa: E402


if __name__ == "__main__":
    run_dmc_transition(ROOT)

