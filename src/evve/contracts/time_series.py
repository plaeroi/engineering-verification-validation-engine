"""Correlated time-series uncertainty contracts for EVVE v0.5.0."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from evve.contracts._enums import StringEnum
from evve.contracts._validators import validate_finite_float, validate_non_empty_str
from evve.contracts.convergence import NumericalAssumption, VerificationWarning
from evve.contracts.results import ResultClassification
from evve.exceptions import ContractError, ResourceLimitError

MAX_TIMESERIES_LENGTH: int = 100_000
MAX_ACF_LAGS: int = 1000


class ESSMethod(StringEnum):
    """Supported effective-sample-size truncation/tapering methods."""

    INITIAL_POSITIVE_SEQUENCE = "initial_positive_sequence"
    GEYER_PAIRED_POSITIVE = "geyer_paired_positive"
    BARTLETT_TAPER = "bartlett_taper"


@dataclass(frozen=True, slots=True)
class TimeSeriesObservation:
    """Ordered time-series observation sequence."""

    series_id: str
    values: tuple[float, ...]
    unit: str = "1"
    sample_interval: float | None = None
    timestamps: tuple[float, ...] | None = None
    time_unit: str = "s"
    provenance: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "series_id", validate_non_empty_str(self.series_id, "series_id"))
        object.__setattr__(self, "unit", validate_non_empty_str(self.unit, "unit"))
        object.__setattr__(self, "time_unit", validate_non_empty_str(self.time_unit, "time_unit"))
        if isinstance(self.values, (str, bytes)) or not isinstance(self.values, Sequence):
            raise ContractError("TimeSeriesObservation.values must be a sequence of finite floats.")
        n = len(self.values)
        if n == 0:
            raise ContractError("TimeSeriesObservation.values must be non-empty.")
        if n > MAX_TIMESERIES_LENGTH:
            raise ResourceLimitError(
                f"TimeSeriesObservation length ({n}) exceeds maximum {MAX_TIMESERIES_LENGTH}."
            )
        object.__setattr__(
            self,
            "values",
            tuple(validate_finite_float(v, f"values[{i}]") for i, v in enumerate(self.values)),
        )

        if self.sample_interval is not None:
            dt = validate_finite_float(self.sample_interval, "sample_interval")
            if dt <= 0.0:
                raise ContractError(f"sample_interval must be > 0.0, got {dt}.")
            object.__setattr__(self, "sample_interval", dt)

        if self.timestamps is not None:
            if len(self.timestamps) != n:
                raise ContractError(
                    f"timestamps length ({len(self.timestamps)}) must match values length ({n})."
                )
            ts = tuple(
                validate_finite_float(t, f"timestamps[{i}]") for i, t in enumerate(self.timestamps)
            )
            for i in range(1, n):
                if ts[i] <= ts[i - 1]:
                    raise ContractError(
                        f"timestamps must be strictly increasing "
                        f"(index {i}: {ts[i]} <= {ts[i - 1]})."
                    )
            object.__setattr__(self, "timestamps", ts)

        if self.provenance is not None:
            object.__setattr__(
                self, "provenance", validate_non_empty_str(self.provenance, "provenance")
            )


@dataclass(frozen=True, slots=True)
class TimeSeriesUncertaintyPolicy:
    """Configuration for stationary time-series uncertainty estimation."""

    min_samples: int = 20
    max_lag: int | None = None
    regularity_rel_tol: float = 1e-6
    mean_drift_ratio_tol: float = 1.0
    variance_ratio_tol: float = 4.0
    fail_on_nonstationary: bool = True
    ess_method: ESSMethod = ESSMethod.INITIAL_POSITIVE_SEQUENCE

    def __post_init__(self) -> None:
        if not isinstance(self.ess_method, ESSMethod):
            try:
                object.__setattr__(self, "ess_method", ESSMethod(self.ess_method))
            except ValueError as exc:
                raise ContractError(f"Unsupported ess_method: {self.ess_method!r}.") from exc
        if isinstance(self.min_samples, bool) or self.min_samples < 4:
            raise ContractError("min_samples must be an integer >= 4.")
        if self.max_lag is not None and (
            isinstance(self.max_lag, bool) or self.max_lag < 1 or self.max_lag > MAX_ACF_LAGS
        ):
            raise ResourceLimitError(f"max_lag must be in 1..{MAX_ACF_LAGS}.")
        for fname in ("regularity_rel_tol", "mean_drift_ratio_tol"):
            val = validate_finite_float(getattr(self, fname), fname)
            if val < 0.0:
                raise ContractError(f"{fname} must be >= 0.0.")
            object.__setattr__(self, fname, val)
        vtol = validate_finite_float(self.variance_ratio_tol, "variance_ratio_tol")
        if vtol < 1.0:
            raise ContractError("variance_ratio_tol must be >= 1.0.")
        object.__setattr__(self, "variance_ratio_tol", vtol)


@dataclass(frozen=True, slots=True)
class AutocorrelationEntry:
    """Single lag autocorrelation entry."""

    lag: int
    rho: float
    pair_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {"lag": self.lag, "rho": self.rho, "pair_count": self.pair_count}


@dataclass(frozen=True, slots=True)
class AutocorrelationResult:
    """Autocorrelation function estimate."""

    estimator: str
    max_lag_evaluated: int
    entries: tuple[AutocorrelationEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {
            "estimator": self.estimator,
            "max_lag_evaluated": self.max_lag_evaluated,
            "entries": [e.to_dict() for e in self.entries],
        }


@dataclass(frozen=True, slots=True)
class EffectiveSampleSizeResult:
    """Effective sample size (n_eff) estimate."""

    sample_count: int
    effective_sample_size: float
    truncation_lag: int
    truncation_rule: str
    autocorrelation_sum: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {
            "sample_count": self.sample_count,
            "effective_sample_size": self.effective_sample_size,
            "truncation_lag": self.truncation_lag,
            "truncation_rule": self.truncation_rule,
            "autocorrelation_sum": self.autocorrelation_sum,
        }


@dataclass(frozen=True, slots=True)
class StationarityDiagnostic:
    """Diagnostic check for mean/variance drift across halves of the time series."""

    stationary_plausible: bool
    first_half_mean: float
    second_half_mean: float
    first_half_var: float
    second_half_var: float
    mean_drift_ratio: float | None
    variance_ratio: float | None
    warnings: tuple[VerificationWarning, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {
            "stationary_plausible": self.stationary_plausible,
            "first_half_mean": self.first_half_mean,
            "second_half_mean": self.second_half_mean,
            "first_half_var": self.first_half_var,
            "second_half_var": self.second_half_var,
            "mean_drift_ratio": self.mean_drift_ratio,
            "variance_ratio": self.variance_ratio,
            "warnings": [w.to_dict() for w in self.warnings],
        }


@dataclass(frozen=True, slots=True)
class TimeSeriesUncertaintyResult:
    """Complete correlated time-series Type A uncertainty result."""

    series_id: str
    unit: str
    sample_count: int
    mean: float
    sample_std: float
    standard_uncertainty_mean: float | None
    classification: ResultClassification
    autocorrelation: AutocorrelationResult | None
    effective_sample_size: EffectiveSampleSizeResult | None
    stationarity: StationarityDiagnostic | None
    assumptions: tuple[NumericalAssumption, ...] = ()
    warnings: tuple[VerificationWarning, ...] = ()
    error_code: str | None = None
    error_message: str | None = None
    evidence_digest: str | None = None
