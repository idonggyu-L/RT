"""Train and evaluate RL policies under abrupt CartPole transition shifts."""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from neuron_adaptation.transition_rl import run_transition_rl  # noqa: E402


if __name__ == "__main__":
    run_transition_rl(ROOT)

