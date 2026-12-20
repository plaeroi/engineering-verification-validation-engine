"""Deterministic Monte Carlo and nonlinear UQ contracts for EVVE v0.5.0."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from evve.contracts._enums import StringEnum
from evve.contracts._validators import validate_finite_float, validate_non_empty_str
from evve.contracts.convergence import NumericalAssumption, VerificationWarning
from evve.contracts.results import ResultClassification
from evve.exceptions import ContractError, ResourceLimitError, ToleranceError

MAX_MC_VARIABLES: int = 64
MAX_MC_SAMPLES: int = 200_000
MAX_MC_BATCHES: int = 100
MAX_MC_STORED_SAMPLES: int = 10_000
MAX_EMPIRICAL_SUPPORT: int = 10_000


class MCDistributionKind(StringEnum):
    """Supported input probability distributions for Monte Carlo sampling."""

    NORMAL = "normal"
    UNIFORM = "uniform"
    TRIANGULAR = "triangular"
    EMPIRICAL = "empirical"


class MCFailurePolicy(StringEnum):
    """Policy when a measurement model is undefined for a sampled input."""

    REJECT_RUN = "reject_run"
    RECORD_INCOMPLETE = "record_incomplete"


class SamplingStrategy(StringEnum):
    """Supported Monte Carlo and Quasi-Monte Carlo sampling strategies."""

    PSEUDORANDOM = "pseudorandom"
    LHS = "lhs"
    QMC_HALTON = "qmc_halton"
    RQMC_HALTON = "rqmc_halton"


class CorrelationModel(StringEnum):
    """Explicit input dependence model."""

    NONE = "none"
    MULTIVARIATE_NORMAL = "multivariate_normal"
    GAUSSIAN_COPULA = "gaussian_copula"


@dataclass(frozen=True, slots=True)
class MonteCarloInput:
    """Single uncertain input variable with an explicitly declared distribution."""

    variable_id: str
    distribution: MCDistributionKind
    unit: str = "1"
    mean: float | None = None
    std: float | None = None
    low: float | None = None
    high: float | None = None
    center: float | None = None
    half_width: float | None = None
    empirical_values: tuple[float, ...] | None = None
    empirical_probs: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "variable_id", validate_non_empty_str(self.variable_id, "variable_id")
        )
        if not isinstance(self.distribution, MCDistributionKind):
            try:
                object.__setattr__(self, "distribution", MCDistributionKind(self.distribution))
            except ValueError as exc:
                raise ContractError(f"Unsupported distribution: {self.distribution!r}.") from exc
        object.__setattr__(self, "unit", validate_non_empty_str(self.unit, "unit"))

        if self.distribution == MCDistributionKind.NORMAL:
            if self.mean is None or self.std is None:
                raise ContractError("NORMAL distribution requires mean and std.")
            object.__setattr__(self, "mean", validate_finite_float(self.mean, "mean"))
            sd = validate_finite_float(self.std, "std")
            if sd < 0.0:
                raise ContractError(f"NORMAL std must be >= 0.0, got {sd}.")
            object.__setattr__(self, "std", sd)
        elif self.distribution == MCDistributionKind.UNIFORM:
            if self.low is None or self.high is None:
                raise ContractError("UNIFORM distribution requires low and high.")
            lo = validate_finite_float(self.low, "low")
            hi = validate_finite_float(self.high, "high")
            if lo >= hi:
                raise ContractError(f"UNIFORM requires low < high, got [{lo}, {hi}].")
            object.__setattr__(self, "low", lo)
            object.__setattr__(self, "high", hi)
        elif self.distribution == MCDistributionKind.TRIANGULAR:
            if self.center is None or self.half_width is None:
                raise ContractError("TRIANGULAR distribution requires center and half_width.")
            c = validate_finite_float(self.center, "center")
            hw = validate_finite_float(self.half_width, "half_width")
            if hw <= 0.0:
                raise ContractError(f"TRIANGULAR half_width must be > 0.0, got {hw}.")
            object.__setattr__(self, "center", c)
            object.__setattr__(self, "half_width", hw)
        else:
            # EMPIRICAL
            if self.empirical_values is None or len(self.empirical_values) == 0:
                raise ContractError("EMPIRICAL distribution requires non-empty empirical_values.")
            if len(self.empirical_values) > MAX_EMPIRICAL_SUPPORT:
                raise ResourceLimitError("empirical_values exceeds MAX_EMPIRICAL_SUPPORT.")
            vals = tuple(
                validate_finite_float(v, f"empirical_values[{i}]")
                for i, v in enumerate(self.empirical_values)
            )
            object.__setattr__(self, "empirical_values", vals)
            if self.empirical_probs is not None:
                if len(self.empirical_probs) != len(vals):
                    raise ContractError("empirical_probs length must match empirical_values.")
                probs = tuple(
                    validate_finite_float(p, f"empirical_probs[{i}]")
                    for i, p in enumerate(self.empirical_probs)
                )
                if any(p < 0.0 for p in probs):
                    raise ContractError("empirical_probs must be non-negative.")
                total_p = math.fsum(probs)
                if abs(total_p - 1.0) > 1e-6:
                    raise ContractError(f"empirical_probs must sum to 1.0, got {total_p}.")
                object.__setattr__(self, "empirical_probs", probs)


@dataclass(frozen=True, slots=True)
class MonteCarloPolicy:
    """Explicit configuration and convergence policy for deterministic Monte Carlo."""

    seed: int
    num_samples: int = 10_000
    num_batches: int = 10
    quantiles: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)
    target_abs_mcse: float | None = None
    target_rel_mcse: float | None = None
    failure_policy: MCFailurePolicy = MCFailurePolicy.REJECT_RUN
    retain_samples: bool = False
    sampling_strategy: SamplingStrategy = SamplingStrategy.PSEUDORANDOM
    correlation_model: CorrelationModel = CorrelationModel.NONE
    num_replicates: int = 8
    skip_halton: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ContractError("MonteCarloPolicy.seed must be an integer.")
        if isinstance(self.num_samples, bool) or not isinstance(self.num_samples, int):
            raise ContractError("num_samples must be an integer.")
        if self.num_samples < 10:
            raise ContractError("num_samples must be >= 10.")
        if self.num_samples > MAX_MC_SAMPLES:
            raise ResourceLimitError(
                f"num_samples ({self.num_samples}) exceeds maximum {MAX_MC_SAMPLES}."
            )
        if isinstance(self.num_batches, bool) or not isinstance(self.num_batches, int):
            raise ContractError("num_batches must be an integer.")
        if self.num_batches < 1 or self.num_batches > MAX_MC_BATCHES:
            raise ResourceLimitError(f"num_batches must be in 1..{MAX_MC_BATCHES}.")
        if self.num_samples < self.num_batches:
            raise ContractError("num_samples must be >= num_batches.")

        qs = tuple(
            validate_finite_float(q, f"quantiles[{i}]") for i, q in enumerate(self.quantiles)
        )
        if any(not (0.0 < q < 1.0) for q in qs):
            raise ContractError("All quantiles must satisfy 0.0 < q < 1.0.")
        object.__setattr__(self, "quantiles", tuple(sorted(set(qs))))

        for fname in ("target_abs_mcse", "target_rel_mcse"):
            val = getattr(self, fname)
            if val is not None:
                fval = validate_finite_float(val, fname)
                if fval <= 0.0:
                    raise ToleranceError(f"{fname} must be > 0.0.")
                object.__setattr__(self, fname, fval)

        if not isinstance(self.failure_policy, MCFailurePolicy):
            object.__setattr__(self, "failure_policy", MCFailurePolicy(self.failure_policy))

        if self.retain_samples and self.num_samples > MAX_MC_STORED_SAMPLES:
            raise ResourceLimitError(
                f"retain_samples=True is limited to {MAX_MC_STORED_SAMPLES} samples."
            )

        if not isinstance(self.sampling_strategy, SamplingStrategy):
            try:
                object.__setattr__(
                    self, "sampling_strategy", SamplingStrategy(self.sampling_strategy)
                )
            except ValueError as exc:
                raise ContractError(
                    f"Unsupported sampling_strategy: {self.sampling_strategy!r}."
                ) from exc

        if not isinstance(self.correlation_model, CorrelationModel):
            try:
                object.__setattr__(
                    self, "correlation_model", CorrelationModel(self.correlation_model)
                )
            except ValueError as exc:
                raise ContractError(
                    f"Unsupported correlation_model: {self.correlation_model!r}."
                ) from exc

        if (
            isinstance(self.num_replicates, bool)
            or self.num_replicates < 2
            or self.num_replicates > 64
        ):
            raise ResourceLimitError("num_replicates must be in 2..64.")
        if isinstance(self.skip_halton, bool) or self.skip_halton < 0 or self.skip_halton > 10_000:
            raise ResourceLimitError("skip_halton must be in 0..10000.")


@dataclass(frozen=True, slots=True)
class MonteCarloBatchDiagnostic:
    """Batch convergence diagnostic for deterministic Monte Carlo."""

    batch_index: int
    batch_size: int
    batch_mean: float
    batch_variance: float
    running_mean: float
    running_std: float
    running_mcse: float
    mean_change: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {
            "batch_index": self.batch_index,
            "batch_size": self.batch_size,
            "batch_mean": self.batch_mean,
            "batch_variance": self.batch_variance,
            "running_mean": self.running_mean,
            "running_std": self.running_std,
            "running_mcse": self.running_mcse,
            "mean_change": self.mean_change,
        }


@dataclass(frozen=True, slots=True)
class MonteCarloSummary:
    """Output distribution statistics from Monte Carlo propagation."""

    sample_count: int
    valid_count: int
    invalid_count: int
    mean: float
    std: float
    mcse: float | None
    minimum: float
    maximum: float
    skewness: float | None
    quantiles: Mapping[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {
            "sample_count": self.sample_count,
            "valid_count": self.valid_count,
            "invalid_count": self.invalid_count,
            "mean": self.mean,
            "std": self.std,
            "mcse": self.mcse,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "skewness": self.skewness,
            "quantiles": dict(self.quantiles),
        }


@dataclass(frozen=True, slots=True)
class MonteCarloDiagnostics:
    """Batch diagnostics and PRNG metadata."""

    batches: tuple[MonteCarloBatchDiagnostic, ...]
    converged_to_target_mcse: bool | None
    prng_algorithm: str
    prng_version: str
    quantile_method: str
    sampling_strategy: str = "pseudorandom"
    correlation_model: str = "none"
    num_replicates: int | None = None
    rqmc_replicate_means: tuple[float, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {
            "batches": [b.to_dict() for b in self.batches],
            "converged_to_target_mcse": self.converged_to_target_mcse,
            "prng_algorithm": self.prng_algorithm,
            "prng_version": self.prng_version,
            "quantile_method": self.quantile_method,
            "sampling_strategy": self.sampling_strategy,
            "correlation_model": self.correlation_model,
            "num_replicates": self.num_replicates,
            "rqmc_replicate_means": (
                list(self.rqmc_replicate_means) if self.rqmc_replicate_means is not None else None
            ),
        }


@dataclass(frozen=True, slots=True)
class MonteCarloResult:
    """Complete result of deterministic Monte Carlo uncertainty propagation."""

    run_id: str
    model_id: str
    output_unit: str
    seed: int
    classification: ResultClassification
    summary: MonteCarloSummary | None
    diagnostics: MonteCarloDiagnostics | None
    retained_samples: tuple[float, ...] = ()
    assumptions: tuple[NumericalAssumption, ...] = ()
    warnings: tuple[VerificationWarning, ...] = ()
    error_code: str | None = None
    error_message: str | None = None
    evidence_digest: str | None = None


@dataclass(frozen=True, slots=True)
class MethodComparisonResult:
    """Comparison between first-order Taylor propagation and Monte Carlo propagation."""

    model_id: str
    output_unit: str
    first_order_value: float
    first_order_uncertainty: float
    mc_mean: float
    mc_std: float
    mc_se: float | None
    relative_std_diff: float | None
    mean_shift: float
    nonlinearity_warnings: tuple[VerificationWarning, ...] = ()
    classification: ResultClassification = ResultClassification.PASS
    evidence_digest: str | None = None
