"""Reproduce the HW3 AdEx example used as a compatibility smoke test."""

import brian2 as b2
import numpy as np
from neurodynex3.adex_model import AdEx
from neurodynex3.tools import input_factory


def main() -> None:
    b2.prefs.codegen.target = "numpy"
    b2.start_scope()
    b2.defaultclock.dt = 0.01 * b2.ms
    current = input_factory.get_step_current(
        t_start=10,
        t_end=200,
        unit_time=b2.ms,
        amplitude=65 * b2.pA,
    )
    _, spikes = AdEx.simulate_AdEx_neuron(
        I_stim=current,
        simulation_time=300 * b2.ms,
    )
    intervals = np.diff(spikes.t / b2.ms)
    print("Spike count:", int(spikes.count[0]))
    print("ISI (ms):", np.round(intervals, 2).tolist())


if __name__ == "__main__":
    main()

