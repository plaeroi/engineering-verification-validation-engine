"""Grid convergence, Richardson extrapolation, and GCI contracts for EVVE v0.2.0."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from evve.contracts._enums import StringEnum
from evve.contracts._validators import validate_finite_float, validate_non_empty_str
from evve.contracts.convergence import NumericalAssumption, VerificationWarning
from evve.contracts.results import ResultClassification
from evve.exceptions import ContractError, ResourceLimitError

MAX_REFINEMENT_LEVELS: int = 32
DEFAULT_THREE_GRID_SAFETY_FACTOR: float = 1.25


class ConvergencePattern(StringEnum):
    """Observed discretization convergence pattern across refinement levels."""

    MONOTONIC = "monotonic"
    OSCILLATORY = "oscillatory"
    DIVERGENT = "divergent"
    INDETERMINATE = "indeterminate"


@dataclass(frozen=True, slots=True)
class MeshResolution:
    """Explicit mesh or timestep resolution descriptor."""

    mesh_id: str
    dimension: int
    spacing: float | None = None
    cell_count: int | None = None
    domain_measure: float | None = None
    refinement_method: str | None = None
    discretization_scheme: str | None = None
    solver_config_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mesh_id", validate_non_empty_str(self.mesh_id, "mesh_id"))
        if isinstance(self.dimension, bool) or self.dimension not in (1, 2, 3):
            raise ContractError(
                f"MeshResolution.dimension must be 1, 2, or 3, got {self.dimension!r}."
            )
        if self.spacing is not None:
            h = validate_finite_float(self.spacing, "spacing")
            if h <= 0.0:
                raise ContractError("MeshResolution.spacing must be strictly positive (> 0.0).")
            object.__setattr__(self, "spacing", h)
        if self.cell_count is not None:
            if isinstance(self.cell_count, bool) or not isinstance(self.cell_count, int):
                raise ContractError("MeshResolution.cell_count must be an integer.")
            if self.cell_count < 1:
                raise ContractError("MeshResolution.cell_count must be >= 1.")
        if self.domain_measure is not None:
            dm = validate_finite_float(self.domain_measure, "domain_measure")
            if dm <= 0.0:
                raise ContractError("MeshResolution.domain_measure must be > 0.0.")
            object.__setattr__(self, "domain_measure", dm)

        if self.spacing is None and (self.cell_count is None or self.domain_measure is None):
            raise ContractError(
                f"MeshResolution '{self.mesh_id}' requires either explicit spacing or "
                "both cell_count and domain_measure to compute effective spacing."
            )

        for opt in ("refinement_method", "discretization_scheme", "solver_config_id"):
            val = getattr(self, opt)
            if val is not None:
                object.__setattr__(self, opt, validate_non_empty_str(val, opt))

    def effective_spacing(self) -> float:
        """Return explicit spacing or h = (domain_measure / cell_count)^(1/dimension)."""
        if self.spacing is not None:
            return self.spacing
        assert self.cell_count is not None and self.domain_measure is not None
        return float((self.domain_measure / self.cell_count) ** (1.0 / self.dimension))


@dataclass(frozen=True, slots=True)
class QuantityOfInterest:
    """Typed Quantity of Interest (QoI) for grid refinement verification."""

    name: str
    value: float
    unit: str
    definition: str
    sampling_method: str = "pointwise"
    location: str | None = None
    solver_config_id: str | None = None
    mesh_id: str | None = None
    uncertainty_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", validate_non_empty_str(self.name, "name"))
        object.__setattr__(self, "value", validate_finite_float(self.value, "value"))
        object.__setattr__(self, "unit", validate_non_empty_str(self.unit, "unit"))
        object.__setattr__(
            self, "definition", validate_non_empty_str(self.definition, "definition")
        )
        object.__setattr__(
            self,
            "sampling_method",
            validate_non_empty_str(self.sampling_method, "sampling_method"),
        )
        for opt in ("location", "solver_config_id", "mesh_id"):
            val = getattr(self, opt)
            if val is not None:
                object.__setattr__(self, opt, validate_non_empty_str(val, opt))
        if not isinstance(self.uncertainty_metadata, Mapping):
            raise ContractError("uncertainty_metadata must be a mapping.")
        object.__setattr__(self, "uncertainty_metadata", dict(self.uncertainty_metadata))


@dataclass(frozen=True, slots=True)
class RefinementLevel:
    """Single simulation level in a mesh/timestep refinement study."""

    level_id: str
    mesh: MeshResolution
    qoi: QuantityOfInterest
    iterative_error_estimate: float | None = None
    provenance: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "level_id", validate_non_empty_str(self.level_id, "level_id"))
        if self.iterative_error_estimate is not None:
            err = validate_finite_float(self.iterative_error_estimate, "iterative_error_estimate")
            if err < 0.0:
                raise ContractError("iterative_error_estimate must be >= 0.0.")
            object.__setattr__(self, "iterative_error_estimate", err)
        if self.provenance is not None:
            object.__setattr__(
                self, "provenance", validate_non_empty_str(self.provenance, "provenance")
            )


@dataclass(frozen=True, slots=True)
class RefinementStudy:
    """Sequence of refinement levels for observed-order, Richardson, and GCI verification."""

    study_id: str
    levels: tuple[RefinementLevel, ...]
    refinement_ratio_tol: float = 1e-6
    safety_factor: float | None = None
    assumed_order: float | None = None
    allow_unequal_ratios: bool = False
    provenance: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "study_id", validate_non_empty_str(self.study_id, "study_id"))
        if not isinstance(self.levels, Sequence) or len(self.levels) == 0:
            raise ContractError("RefinementStudy.levels must be a non-empty sequence.")
        if len(self.levels) > MAX_REFINEMENT_LEVELS:
            raise ResourceLimitError(
                f"RefinementStudy levels ({len(self.levels)}) exceeds maximum "
                f"{MAX_REFINEMENT_LEVELS}."
            )
        object.__setattr__(self, "levels", tuple(self.levels))

        rtol = validate_finite_float(self.refinement_ratio_tol, "refinement_ratio_tol")
        if rtol < 0.0:
            raise ContractError("refinement_ratio_tol must be >= 0.0.")
        object.__setattr__(self, "refinement_ratio_tol", rtol)

        if self.safety_factor is not None:
            fs = validate_finite_float(self.safety_factor, "safety_factor")
            if fs < 1.0:
                raise ContractError("safety_factor must be >= 1.0.")
            object.__setattr__(self, "safety_factor", fs)

        if self.assumed_order is not None:
            p = validate_finite_float(self.assumed_order, "assumed_order")
            if p <= 0.0:
                raise ContractError("assumed_order must be strictly positive (> 0.0).")
            object.__setattr__(self, "assumed_order", p)

        if self.provenance is not None:
            object.__setattr__(
                self, "provenance", validate_non_empty_str(self.provenance, "provenance")
            )


@dataclass(frozen=True, slots=True)
class ObservedOrderResult:
    """Result of observed order-of-accuracy estimation on a three-grid triplet."""

    observed_order: float | None
    pattern: ConvergencePattern
    refinement_ratio: float | None
    r12: float
    r23: float
    f1: float
    f2: float
    f3: float
    well_conditioned: bool
    assumptions: tuple[NumericalAssumption, ...] = ()
    warnings: tuple[VerificationWarning, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {
            "observed_order": self.observed_order,
            "pattern": self.pattern.value,
            "refinement_ratio": self.refinement_ratio,
            "r12": self.r12,
            "r23": self.r23,
            "f1": self.f1,
            "f2": self.f2,
            "f3": self.f3,
            "well_conditioned": self.well_conditioned,
            "assumptions": [a.to_dict() for a in self.assumptions],
            "warnings": [w.to_dict() for w in self.warnings],
        }


@dataclass(frozen=True, slots=True)
class RichardsonResult:
    """Result of Richardson extrapolation."""

    fine_value: float
    medium_value: float
    coarse_value: float | None
    order_used: float
    order_source: str
    refinement_ratio: float
    extrapolated_value: float
    estimated_fine_error: float
    estimated_fine_relative_error: float | None
    unit: str
    assumptions: tuple[NumericalAssumption, ...] = ()
    warnings: tuple[VerificationWarning, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {
            "fine_value": self.fine_value,
            "medium_value": self.medium_value,
            "coarse_value": self.coarse_value,
            "order_used": self.order_used,
            "order_source": self.order_source,
            "refinement_ratio": self.refinement_ratio,
            "extrapolated_value": self.extrapolated_value,
            "estimated_fine_error": self.estimated_fine_error,
            "estimated_fine_relative_error": self.estimated_fine_relative_error,
            "unit": self.unit,
            "assumptions": [a.to_dict() for a in self.assumptions],
            "warnings": [w.to_dict() for w in self.warnings],
        }


@dataclass(frozen=True, slots=True)
class GCIResult:
    """Result of Grid Convergence Index (GCI) calculation."""

    safety_factor: float
    safety_factor_policy: str
    refinement_ratio: float
    order_used: float
    order_source: str
    gci_12_relative: float | None
    gci_23_relative: float | None
    gci_12_absolute: float
    gci_23_absolute: float | None
    asymptotic_range_ratio: float | None
    unit: str
    assumptions: tuple[NumericalAssumption, ...] = ()
    warnings: tuple[VerificationWarning, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {
            "safety_factor": self.safety_factor,
            "safety_factor_policy": self.safety_factor_policy,
            "refinement_ratio": self.refinement_ratio,
            "order_used": self.order_used,
            "order_source": self.order_source,
            "gci_12_relative": self.gci_12_relative,
            "gci_23_relative": self.gci_23_relative,
            "gci_12_absolute": self.gci_12_absolute,
            "gci_23_absolute": self.gci_23_absolute,
            "asymptotic_range_ratio": self.asymptotic_range_ratio,
            "unit": self.unit,
            "assumptions": [a.to_dict() for a in self.assumptions],
            "warnings": [w.to_dict() for w in self.warnings],
        }


@dataclass(frozen=True, slots=True)
class GridVerificationReport:
    """Complete grid refinement verification report."""

    study_id: str
    classification: ResultClassification
    level_count: int
    ordered_mesh_ids: tuple[str, ...]
    ordered_spacings: tuple[float, ...]
    ordered_values: tuple[float, ...]
    unit: str
    observed_order: ObservedOrderResult | None
    richardson: RichardsonResult | None
    gci: GCIResult | None
    assumptions: tuple[NumericalAssumption, ...] = ()
    warnings: tuple[VerificationWarning, ...] = ()
    error_code: str | None = None
    error_message: str | None = None
    evidence_digest: str | None = None
