"""Iterative convergence and residual-history contracts for EVVE v0.2.0."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from evve.contracts._enums import StringEnum
from evve.contracts._validators import validate_finite_float, validate_non_empty_str
from evve.contracts.results import ResultClassification
from evve.exceptions import ContractError, ResourceLimitError

MAX_RESIDUAL_SERIES: int = 32
MAX_RESIDUAL_ITERATIONS: int = 100_000


class ResidualNormalization(StringEnum):
    """Explicit residual normalization policies."""

    NONE = "none"
    INITIAL = "initial"
    SCALE = "scale"


class ConvergenceStatus(StringEnum):
    """Iterative convergence diagnostic statuses."""

    CONVERGED = "CONVERGED"
    NOT_CONVERGED = "NOT_CONVERGED"
    STAGNATING = "STAGNATING"
    OSCILLATING = "OSCILLATING"
    DIVERGING = "DIVERGING"
    INCONCLUSIVE = "INCONCLUSIVE"


@dataclass(frozen=True, slots=True)
class NumericalAssumption:
    """Explicitly recorded scientific or numerical assumption."""

    assumption_id: str
    statement: str
    category: str = "numerical"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "assumption_id", validate_non_empty_str(self.assumption_id, "assumption_id")
        )
        object.__setattr__(self, "statement", validate_non_empty_str(self.statement, "statement"))
        object.__setattr__(self, "category", validate_non_empty_str(self.category, "category"))

    def to_dict(self) -> dict[str, str]:
        """Serialize to deterministic dictionary."""
        return {
            "assumption_id": self.assumption_id,
            "statement": self.statement,
            "category": self.category,
        }


@dataclass(frozen=True, slots=True)
class VerificationWarning:
    """Structured diagnostic warning."""

    code: str
    message: str
    severity: str = "warning"

    def __post_init__(self) -> None:
        object.__setattr__(self, "code", validate_non_empty_str(self.code, "code"))
        object.__setattr__(self, "message", validate_non_empty_str(self.message, "message"))
        object.__setattr__(self, "severity", validate_non_empty_str(self.severity, "severity"))

    def to_dict(self) -> dict[str, str]:
        """Serialize to deterministic dictionary."""
        return {"code": self.code, "message": self.message, "severity": self.severity}


@dataclass(frozen=True, slots=True)
class ResidualSeries:
    """Single named solver residual series."""

    series_id: str
    values: tuple[float, ...]
    residual_definition: str
    unit: str = "1"
    signed: bool = False
    required: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "series_id", validate_non_empty_str(self.series_id, "series_id"))
        object.__setattr__(
            self,
            "residual_definition",
            validate_non_empty_str(self.residual_definition, "residual_definition"),
        )
        object.__setattr__(self, "unit", validate_non_empty_str(self.unit, "unit"))

        if not isinstance(self.values, Sequence) or isinstance(self.values, (str, bytes)):
            raise ContractError("ResidualSeries.values must be a sequence of finite numbers.")
        if len(self.values) == 0:
            raise ContractError(f"ResidualSeries '{self.series_id}' must be non-empty.")
        if len(self.values) > MAX_RESIDUAL_ITERATIONS:
            raise ResourceLimitError(
                f"ResidualSeries '{self.series_id}' length {len(self.values)} exceeds "
                f"maximum {MAX_RESIDUAL_ITERATIONS}."
            )
        vals = tuple(
            validate_finite_float(v, f"series[{self.series_id}].values[{i}]")
            for i, v in enumerate(self.values)
        )
        if not self.signed and any(v < 0.0 for v in vals):
            raise ContractError(
                f"ResidualSeries '{self.series_id}' contains negative values while signed=False."
            )
        object.__setattr__(self, "values", vals)


@dataclass(frozen=True, slots=True)
class ResidualHistory:
    """Complete solver residual history with strictly increasing iteration indices."""

    history_id: str
    iterations: tuple[int, ...]
    series: tuple[ResidualSeries, ...]
    normalization: ResidualNormalization = ResidualNormalization.NONE
    normalization_scale: float | None = None
    qoi_history: tuple[float, ...] | None = None
    solver_stopping_criteria: Mapping[str, Any] = field(default_factory=dict)
    provenance: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "history_id", validate_non_empty_str(self.history_id, "history_id")
        )
        if not isinstance(self.normalization, ResidualNormalization):
            object.__setattr__(self, "normalization", ResidualNormalization(self.normalization))
        if self.normalization_scale is not None:
            scale = validate_finite_float(self.normalization_scale, "normalization_scale")
            if scale <= 0.0:
                raise ContractError("normalization_scale must be strictly positive (> 0.0).")
            object.__setattr__(self, "normalization_scale", scale)
        elif self.normalization == ResidualNormalization.SCALE:
            raise ContractError("normalization_scale is required when normalization is 'scale'.")

        if not isinstance(self.iterations, Sequence) or isinstance(self.iterations, (str, bytes)):
            raise ContractError("iterations must be a sequence of integers.")
        if len(self.iterations) == 0:
            raise ContractError("ResidualHistory.iterations must be non-empty.")
        if len(self.iterations) > MAX_RESIDUAL_ITERATIONS:
            raise ResourceLimitError(
                f"ResidualHistory iterations ({len(self.iterations)}) exceeds limit "
                f"{MAX_RESIDUAL_ITERATIONS}."
            )
        iters: list[int] = []
        for idx, it in enumerate(self.iterations):
            if isinstance(it, bool) or not isinstance(it, int) or it < 0:
                raise ContractError(
                    f"iterations[{idx}] must be a non-negative integer, got {it!r}."
                )
            if idx > 0 and it <= iters[idx - 1]:
                raise ContractError(
                    f"iterations must be strictly increasing "
                    f"(index {idx}: {it} <= {iters[idx - 1]})."
                )
            iters.append(it)
        object.__setattr__(self, "iterations", tuple(iters))

        if not isinstance(self.series, Sequence) or len(self.series) == 0:
            raise ContractError("ResidualHistory.series must be a non-empty sequence.")
        if len(self.series) > MAX_RESIDUAL_SERIES:
            raise ResourceLimitError(
                f"ResidualHistory series count ({len(self.series)}) exceeds limit "
                f"{MAX_RESIDUAL_SERIES}."
            )
        seen_ids: set[str] = set()
        for s in self.series:
            if s.series_id in seen_ids:
                raise ContractError(f"Duplicate residual series_id: {s.series_id!r}.")
            seen_ids.add(s.series_id)
            if len(s.values) != len(iters):
                raise ContractError(
                    f"Series '{s.series_id}' length ({len(s.values)}) does not match "
                    f"iterations length ({len(iters)})."
                )
        object.__setattr__(self, "series", tuple(self.series))

        if self.qoi_history is not None:
            if len(self.qoi_history) != len(iters):
                raise ContractError(
                    f"qoi_history length ({len(self.qoi_history)}) must match "
                    f"iterations length ({len(iters)})."
                )
            object.__setattr__(
                self,
                "qoi_history",
                tuple(
                    validate_finite_float(v, f"qoi_history[{i}]")
                    for i, v in enumerate(self.qoi_history)
                ),
            )

        if not isinstance(self.solver_stopping_criteria, Mapping):
            raise ContractError("solver_stopping_criteria must be a mapping.")
        object.__setattr__(self, "solver_stopping_criteria", dict(self.solver_stopping_criteria))
        if self.provenance is not None:
            object.__setattr__(
                self, "provenance", validate_non_empty_str(self.provenance, "provenance")
            )


@dataclass(frozen=True, slots=True)
class ConvergencePolicy:
    """User-configurable diagnostic policy for iterative residual analysis."""

    absolute_threshold: float | None = None
    relative_reduction_threshold: float | None = None
    max_iterations: int | None = None
    normalization: ResidualNormalization = ResidualNormalization.NONE
    normalization_scale: float | None = None
    window_size: int = 5
    stagnation_slope_tol: float = 1e-3
    divergence_slope_tol: float = 1e-2
    oscillation_sign_changes_min: int = 3
    qoi_stability_tol: float | None = None
    require_stable_convergence: bool = False

    def __post_init__(self) -> None:
        if self.absolute_threshold is not None:
            val = validate_finite_float(self.absolute_threshold, "absolute_threshold")
            if val < 0.0:
                raise ContractError("absolute_threshold must be >= 0.0.")
            object.__setattr__(self, "absolute_threshold", val)

        if self.relative_reduction_threshold is not None:
            val = validate_finite_float(
                self.relative_reduction_threshold, "relative_reduction_threshold"
            )
            if val <= 0.0:
                raise ContractError("relative_reduction_threshold must be > 0.0.")
            object.__setattr__(self, "relative_reduction_threshold", val)

        if self.max_iterations is not None:
            if isinstance(self.max_iterations, bool) or not isinstance(self.max_iterations, int):
                raise ContractError("max_iterations must be an integer.")
            if self.max_iterations < 1:
                raise ContractError("max_iterations must be >= 1.")

        if not isinstance(self.normalization, ResidualNormalization):
            object.__setattr__(self, "normalization", ResidualNormalization(self.normalization))
        if self.normalization_scale is not None:
            scale = validate_finite_float(self.normalization_scale, "normalization_scale")
            if scale <= 0.0:
                raise ContractError("normalization_scale must be > 0.0.")
            object.__setattr__(self, "normalization_scale", scale)
        elif self.normalization == ResidualNormalization.SCALE:
            raise ContractError(
                "normalization_scale must be supplied when normalization is 'scale'."
            )

        if isinstance(self.window_size, bool) or not isinstance(self.window_size, int):
            raise ContractError("window_size must be an integer.")
        if self.window_size < 2:
            raise ContractError("window_size must be >= 2.")

        stag = validate_finite_float(self.stagnation_slope_tol, "stagnation_slope_tol")
        if stag < 0.0:
            raise ContractError("stagnation_slope_tol must be >= 0.0.")
        object.__setattr__(self, "stagnation_slope_tol", stag)

        div = validate_finite_float(self.divergence_slope_tol, "divergence_slope_tol")
        if div <= 0.0:
            raise ContractError("divergence_slope_tol must be > 0.0.")
        object.__setattr__(self, "divergence_slope_tol", div)

        if (
            isinstance(self.oscillation_sign_changes_min, bool)
            or not isinstance(self.oscillation_sign_changes_min, int)
            or self.oscillation_sign_changes_min < 1
        ):
            raise ContractError("oscillation_sign_changes_min must be an integer >= 1.")

        if self.qoi_stability_tol is not None:
            qtol = validate_finite_float(self.qoi_stability_tol, "qoi_stability_tol")
            if qtol < 0.0:
                raise ContractError("qoi_stability_tol must be >= 0.0.")
            object.__setattr__(self, "qoi_stability_tol", qtol)


@dataclass(frozen=True, slots=True)
class ResidualMetrics:
    """Computed metrics for a single residual series."""

    series_id: str
    sample_count: int
    initial_residual: float
    final_residual: float
    min_residual: float
    max_residual: float
    absolute_reduction: float
    reduction_ratio: float | None
    log10_reduction: float | None
    geometric_mean_reduction_factor: float | None
    recent_window_slope: float | None
    recent_window_variability: float | None
    threshold_crossings: int
    zero_residual_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a deterministic dictionary."""
        return {
            "series_id": self.series_id,
            "sample_count": self.sample_count,
            "initial_residual": self.initial_residual,
            "final_residual": self.final_residual,
            "min_residual": self.min_residual,
            "max_residual": self.max_residual,
            "absolute_reduction": self.absolute_reduction,
            "reduction_ratio": self.reduction_ratio,
            "log10_reduction": self.log10_reduction,
            "geometric_mean_reduction_factor": self.geometric_mean_reduction_factor,
            "recent_window_slope": self.recent_window_slope,
            "recent_window_variability": self.recent_window_variability,
            "threshold_crossings": self.threshold_crossings,
            "zero_residual_count": self.zero_residual_count,
        }


@dataclass(frozen=True, slots=True)
class ConvergenceDiagnostic:
    """Per-series convergence diagnostic outcome."""

    series_id: str
    status: ConvergenceStatus
    metrics: ResidualMetrics
    threshold_satisfied: bool | None
    stagnating: bool
    oscillating: bool
    diverging: bool
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnostic to deterministic dictionary."""
        return {
            "series_id": self.series_id,
            "status": self.status.value,
            "metrics": self.metrics.to_dict(),
            "threshold_satisfied": self.threshold_satisfied,
            "stagnating": self.stagnating,
            "oscillating": self.oscillating,
            "diverging": self.diverging,
            "notes": list(self.notes),
        }


@dataclass(frozen=True, slots=True)
class ConvergenceResult:
    """Global iterative convergence analysis result."""

    history_id: str
    global_status: ConvergenceStatus
    verification_classification: ResultClassification
    aggregation_rule: str
    diagnostics: tuple[ConvergenceDiagnostic, ...]
    assumptions: tuple[NumericalAssumption, ...] = ()
    warnings: tuple[VerificationWarning, ...] = ()
    evidence_digest: str | None = None
