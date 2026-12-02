"""Run expert-free AdEx/Bayesian TTT on DMC CartPole friction shifts."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from neuron_adaptation.dmc_continual_friction import run_continual_friction


if __name__ == "__main__":
    run_continual_friction(ROOT)
