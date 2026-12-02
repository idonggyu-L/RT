"""Two-timescale transition adaptation without transition-class experts.

The fast path is an AdEx-inspired event detector.  It turns normalized
one-step transition surprise into a sparse burst of test-time-training work.
The slow path follows Lee, Shimojo & O'Doherty's Bayesian reliability idea:
prediction errors are categorized, a Dirichlet posterior is maintained, and
zero-error reliability is the posterior mean-to-variance ratio.  A dynamical
push-pull state then arbitrates between a frozen base controller and one
online-adapted recovery controller.

This module deliberately does not implement a task-specific learner.  The
caller owns the transition predictor, policy adapter and TTT loss; this module
only decides *when* to update and *how much* control to assign to recovery.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


ZERO_ERROR = 0
NEGATIVE_ERROR = 1
POSITIVE_ERROR = 2


@dataclass
class BayesianReliability:
    """Discounted Dirichlet estimate of zero-prediction-error reliability.

    ``forgetting=1`` reproduces an accumulating Dirichlet count.  A value just
    below one is useful in continual settings because ancient environments
    should not dominate the current reliability estimate.
    """

    tolerance: float = 1.0
    forgetting: float = 1.0
    prior: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=float))
    evidence: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))

    def __post_init__(self) -> None:
        self.prior = np.asarray(self.prior, dtype=float).copy()
        self.evidence = np.asarray(self.evidence, dtype=float).copy()
        if self.prior.shape != (3,) or self.evidence.shape != (3,):
            raise ValueError("prior and evidence must contain three PE categories")
        if np.any(self.prior <= 0.0):
            raise ValueError("Dirichlet prior parameters must be positive")
        if not 0.0 < self.forgetting <= 1.0:
            raise ValueError("forgetting must lie in (0, 1]")

    def category(self, prediction_error: float) -> int:
        if prediction_error < -self.tolerance:
            return NEGATIVE_ERROR
        if prediction_error > self.tolerance:
            return POSITIVE_ERROR
        return ZERO_ERROR

    def update(self, prediction_error: float) -> int:
        category = self.category(float(prediction_error))
        self.evidence *= self.forgetting
        self.evidence[category] += 1.0
        return category

    @property
    def posterior(self) -> np.ndarray:
        return self.prior + self.evidence

    def mean_and_variance(self) -> tuple[np.ndarray, np.ndarray]:
        alpha = self.posterior
        total = float(alpha.sum())
        mean = alpha / total
        variance = alpha * (total - alpha) / (total**2 * (total + 1.0))
        return mean, variance

    def reliability_components(self) -> np.ndarray:
        mean, variance = self.mean_and_variance()
        return mean / np.maximum(variance, 1e-12)

    def zero_error_reliability(self, normalized: bool = True) -> float:
        components = self.reliability_components()
        value = components[ZERO_ERROR]
        if normalized:
            value /= components.sum()
        return float(value)


@dataclass(frozen=True)
class AdExGateState:
    spike: bool
    recovery_active: bool
    voltage: float
    adaptation_current: float
    drive: float


@dataclass
class AdExTTTGate:
    """AdEx-inspired accumulator that schedules sparse TTT update bursts."""

    tau_voltage_steps: float = 3.0
    tau_adaptation_steps: float = 80.0
    threshold: float = 1.0
    delta: float = 0.20
    reset: float = 0.0
    spike_increment: float = 0.8
    surprise_floor: float = 0.20
    surprise_gain: float = 2.2
    risk_gain: float = 1.5
    recovery_duration_steps: int = 12
    voltage: float = 0.0
    adaptation_current: float = 0.0
    recovery_steps_remaining: int = 0

    def step(self, normalized_surprise: float, failure_risk: float = 0.0) -> AdExGateState:
        surprise = max(float(normalized_surprise) - self.surprise_floor, 0.0)
        risk = float(np.clip(failure_risk, 0.0, 1.0))
        drive = self.surprise_gain * surprise + self.risk_gain * risk
        exponential = self.delta * np.exp(
            np.clip((self.voltage - self.threshold) / self.delta, -20.0, 4.0)
        )
        self.voltage += (
            -self.voltage - self.adaptation_current + drive + exponential
        ) / self.tau_voltage_steps
        self.adaptation_current += (
            -self.adaptation_current / self.tau_adaptation_steps
        )
        spike = self.voltage >= self.threshold
        if spike:
            self.voltage = self.reset
            self.adaptation_current += self.spike_increment
            self.recovery_steps_remaining = self.recovery_duration_steps
        active = self.recovery_steps_remaining > 0
        if active:
            self.recovery_steps_remaining -= 1
        return AdExGateState(
            spike=bool(spike),
            recovery_active=bool(active),
            voltage=float(self.voltage),
            adaptation_current=float(self.adaptation_current),
            drive=float(drive),
        )


@dataclass
class CUSUMChangeDetector:
    """One-sided sequential CUSUM detector for normalized transition SPE."""

    reference_value: float = 0.30
    threshold: float = 8.0
    statistic: float = 0.0

    def step(self, value: float) -> bool:
        self.statistic = max(
            0.0, self.statistic + float(value) - self.reference_value
        )
        event = self.statistic >= self.threshold
        if event:
            self.statistic = 0.0
        return bool(event)


@dataclass
class PageHinkleyChangeDetector:
    """Page-Hinkley mean-shift detector for normalized transition SPE."""

    delta: float = 0.05
    threshold: float = 6.0
    count: int = 0
    running_mean: float = 0.0
    cumulative: float = 0.0
    minimum_cumulative: float = 0.0

    def reset(self) -> None:
        self.count = 0
        self.running_mean = 0.0
        self.cumulative = 0.0
        self.minimum_cumulative = 0.0

    def step(self, value: float) -> bool:
        self.count += 1
        sample = float(value)
        self.running_mean += (sample - self.running_mean) / self.count
        self.cumulative += sample - self.running_mean - self.delta
        self.minimum_cumulative = min(self.minimum_cumulative, self.cumulative)
        event = self.cumulative - self.minimum_cumulative >= self.threshold
        if event:
            self.reset()
        return bool(event)


@dataclass
class DynamicBayesianArbitrator:
    """Original two-state probability-mass flow, remapped to recovery control.

    The paper's MF state is the frozen/habitual base controller and its MB
    state is the transition-aware online-adapted controller.  Consequently
    ``adapted_probability`` is :math:`p_MB`, ``base_to_adapt_rate`` is
    :math:`alpha(chi_MF)`, and ``adapt_to_base_rate`` is
    :math:`beta(chi_MB)`.

    The numerical defaults reproduce the boundary values printed in the
    supplement: alpha(1)=0.1 and beta(1)=0.01.  ``for_recovery_control`` uses
    the same equations but reverses the equal-reliability bias so a healthy
    frozen policy remains the default in a continual-control benchmark.
    """

    base_reliability: BayesianReliability = field(default_factory=BayesianReliability)
    adapted_reliability: BayesianReliability = field(default_factory=BayesianReliability)
    adapted_probability: float = 0.0
    maximum_base_to_adapt_rate: float = 1.0
    maximum_adapt_to_base_rate: float = 0.10
    base_to_adapt_at_unit_reliability: float = 0.10
    adapt_to_base_at_unit_reliability: float = 0.01
    integration_dt: float = 1.0
    last_base_to_adapt_rate: float = 0.0
    last_adapt_to_base_rate: float = 0.0

    @staticmethod
    def _boundary_steepness(maximum_rate: float, rate_at_one: float) -> float:
        if maximum_rate < 2.0 * rate_at_one:
            raise ValueError("paper boundary requires maximum_rate >= 2 * rate_at_one")
        return float(np.log(maximum_rate / rate_at_one - 1.0))

    @classmethod
    def for_recovery_control(cls) -> "DynamicBayesianArbitrator":
        """Text-consistent base bias while retaining the paper's equations.

        The supplement's prose says equal reliability should drift toward the
        habitual MF controller, while its printed alpha(1)=0.1, beta(1)=0.01
        values mathematically drift toward MB.  This constructor uses
        alpha(1)=0.01 and beta(1)=0.10, matching the prose and our desired
        frozen-base default.  Both choices are reported as an ablation.
        """
        return cls(
            maximum_base_to_adapt_rate=1.0,
            maximum_adapt_to_base_rate=0.20,
            base_to_adapt_at_unit_reliability=0.01,
            adapt_to_base_at_unit_reliability=0.10,
        )

    def transition_rates(self) -> tuple[float, float]:
        base_rel = self.base_reliability.zero_error_reliability()
        adapted_rel = self.adapted_reliability.zero_error_reliability()
        b_alpha = self._boundary_steepness(
            self.maximum_base_to_adapt_rate,
            self.base_to_adapt_at_unit_reliability,
        )
        b_beta = self._boundary_steepness(
            self.maximum_adapt_to_base_rate,
            self.adapt_to_base_at_unit_reliability,
        )
        alpha = self.maximum_base_to_adapt_rate / (
            1.0 + np.exp(np.clip(b_alpha * base_rel, -40.0, 40.0))
        )
        beta = self.maximum_adapt_to_base_rate / (
            1.0 + np.exp(np.clip(b_beta * adapted_rel, -40.0, 40.0))
        )
        return float(alpha), float(beta)

    def equilibrium_and_time_constant(self) -> tuple[float, float]:
        alpha, beta = self.transition_rates()
        total = max(alpha + beta, 1e-12)
        return float(alpha / total), float(1.0 / total)

    def update(self, base_prediction_error: float, adapted_prediction_error: float) -> float:
        self.base_reliability.update(base_prediction_error)
        self.adapted_reliability.update(adapted_prediction_error)
        base_to_adapt, adapt_to_base = self.transition_rates()
        self.last_base_to_adapt_rate = base_to_adapt
        self.last_adapt_to_base_rate = adapt_to_base
        probability = float(self.adapted_probability)
        probability += self.integration_dt * (
            base_to_adapt * (1.0 - probability) - adapt_to_base * probability
        )
        self.adapted_probability = float(np.clip(probability, 0.0, 1.0))
        return self.adapted_probability


@dataclass(frozen=True)
class RecoveryDecision:
    """Decision applied from the next environment action onward."""

    ttt_updates: int
    learning_rate_scale: float
    adapted_control_weight: float
    adex_spike: bool
    recovery_active: bool
    base_reliability: float
    adapted_reliability: float


@dataclass
class TwoTimescaleAdapter:
    """Causal coordinator for AdEx-triggered TTT and Bayesian arbitration."""

    gate: AdExTTTGate = field(default_factory=AdExTTTGate)
    arbitrator: DynamicBayesianArbitrator = field(
        default_factory=DynamicBayesianArbitrator.for_recovery_control
    )
    fast_recovery_weight: float = 0.75
    spike_update_steps: int = 8
    active_update_steps: int = 1
    _fast_active: bool = False

    @property
    def adapted_control_weight(self) -> float:
        weight = self.arbitrator.adapted_probability
        if self._fast_active:
            weight = max(weight, self.fast_recovery_weight)
        return float(np.clip(weight, 0.0, 1.0))

    def action(self, base_action: np.ndarray | float, adapted_action: np.ndarray | float):
        """Blend actions using only evidence available before the current step."""
        weight = self.adapted_control_weight
        base = np.asarray(base_action, dtype=float)
        adapted = np.asarray(adapted_action, dtype=float)
        mixed = (1.0 - weight) * base + weight * adapted
        if mixed.ndim == 0:
            return float(mixed)
        return mixed

    def observe(
        self,
        base_prediction_error: float,
        adapted_prediction_error: float,
        normalized_surprise: float,
        failure_risk: float = 0.0,
    ) -> RecoveryDecision:
        """Update fast and slow states after observing ``s[t+1]``.

        The returned schedule and control weight must therefore be used only
        for TTT updates and actions after the just-observed transition.
        """
        gate_state = self.gate.step(normalized_surprise, failure_risk)
        self._fast_active = gate_state.recovery_active
        self.arbitrator.update(base_prediction_error, adapted_prediction_error)
        if gate_state.spike:
            updates = self.spike_update_steps
            learning_rate_scale = 4.0
        elif gate_state.recovery_active:
            updates = self.active_update_steps
            learning_rate_scale = 1.0
        else:
            updates = 0
            learning_rate_scale = 0.0
        return RecoveryDecision(
            ttt_updates=updates,
            learning_rate_scale=learning_rate_scale,
            adapted_control_weight=self.adapted_control_weight,
            adex_spike=gate_state.spike,
            recovery_active=gate_state.recovery_active,
            base_reliability=self.arbitrator.base_reliability.zero_error_reliability(),
            adapted_reliability=self.arbitrator.adapted_reliability.zero_error_reliability(),
        )
