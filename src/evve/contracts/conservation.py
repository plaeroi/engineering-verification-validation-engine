"""Conservation law, control-volume, flux, source, and storage contracts for EVVE v0.3.0."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from evve.contracts._enums import StringEnum
from evve.contracts._validators import validate_finite_float, validate_non_empty_str
from evve.contracts.convergence import NumericalAssumption, VerificationWarning
from evve.contracts.results import ResultClassification
from evve.exceptions import ContractError, ResourceLimitError, ToleranceError

MAX_BOUNDARIES: int = 1024
MAX_SOURCE_TERMS: int = 1024
MAX_VECTOR_COMPONENTS: int = 3


class ConservedQuantityKind(StringEnum):
    """Supported conserved physical quantity families."""

    MASS = "mass"
    ENERGY = "energy"
    SCALAR = "scalar"


class FluxMode(StringEnum):
    """Explicit boundary flux representation modes."""

    INTEGRATED = "integrated"
    NORMAL_DENSITY = "normal_density"
    VECTOR_DENSITY = "vector_density"


class SourceMode(StringEnum):
    """Explicit volumetric source representation modes."""

    INTEGRATED = "integrated"
    VOLUMETRIC_DENSITY = "volumetric_density"


class StorageMode(StringEnum):
    """Explicit control-volume storage rate modes."""

    STEADY_ZERO = "steady_zero"
    EXPLICIT_RATE = "explicit_rate"
    BACKWARD_DIFFERENCE = "backward_difference"


class BalanceNormalization(StringEnum):
    """Normalization policy for conservation imbalance and relative tolerance."""

    NONE = "none"
    MAX_ABS_TERM = "max_abs_term"
    SUM_ABS_TERMS = "sum_abs_terms"
    CHARACTERISTIC_RATE = "characteristic_rate"


@dataclass(frozen=True, slots=True)
class ConservedQuantity:
    """Definition of the conserved physical quantity."""

    name: str
    kind: ConservedQuantityKind
    rate_unit: str
    quantity_unit: str | None = None
    description: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", validate_non_empty_str(self.name, "name"))
        if not isinstance(self.kind, ConservedQuantityKind):
            try:
                object.__setattr__(self, "kind", ConservedQuantityKind(self.kind))
            except ValueError as exc:
                raise ContractError(f"Unsupported conserved quantity kind: {self.kind!r}.") from exc
        object.__setattr__(self, "rate_unit", validate_non_empty_str(self.rate_unit, "rate_unit"))
        if self.quantity_unit is not None:
            object.__setattr__(
                self, "quantity_unit", validate_non_empty_str(self.quantity_unit, "quantity_unit")
            )
        if self.description is not None:
            object.__setattr__(
                self, "description", validate_non_empty_str(self.description, "description")
            )


@dataclass(frozen=True, slots=True)
class ControlVolume:
    """Control-volume contract with explicit boundary identifiers and state declaration."""

    cv_id: str
    conserved_quantity: ConservedQuantity
    steady_state: bool
    boundary_ids: tuple[str, ...]
    volume: float | None = None
    volume_unit: str | None = None
    coordinate_frame: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    provenance: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "cv_id", validate_non_empty_str(self.cv_id, "cv_id"))
        if not isinstance(self.steady_state, bool):
            raise ContractError("ControlVolume.steady_state must be a boolean.")
        if not isinstance(self.boundary_ids, Sequence) or isinstance(
            self.boundary_ids, (str, bytes)
        ):
            raise ContractError("ControlVolume.boundary_ids must be a sequence of strings.")
        if len(self.boundary_ids) == 0:
            raise ContractError("ControlVolume.boundary_ids must be non-empty.")
        if len(self.boundary_ids) > MAX_BOUNDARIES:
            raise ResourceLimitError(
                f"ControlVolume boundary count ({len(self.boundary_ids)}) exceeds {MAX_BOUNDARIES}."
            )
        validated_ids = tuple(
            validate_non_empty_str(bid, f"boundary_ids[{i}]")
            for i, bid in enumerate(self.boundary_ids)
        )
        if len(set(validated_ids)) != len(validated_ids):
            raise ContractError("ControlVolume.boundary_ids must be unique.")
        object.__setattr__(self, "boundary_ids", validated_ids)

        if self.volume is not None:
            vol = validate_finite_float(self.volume, "volume")
            if vol <= 0.0:
                raise ContractError(f"ControlVolume.volume must be > 0.0, got {vol}.")
            object.__setattr__(self, "volume", vol)
            if self.volume_unit is None:
                raise ContractError(
                    "ControlVolume.volume_unit is required when volume is provided."
                )
            object.__setattr__(
                self, "volume_unit", validate_non_empty_str(self.volume_unit, "volume_unit")
            )
        elif self.volume_unit is not None:
            object.__setattr__(
                self, "volume_unit", validate_non_empty_str(self.volume_unit, "volume_unit")
            )

        if self.coordinate_frame is not None:
            object.__setattr__(
                self,
                "coordinate_frame",
                validate_non_empty_str(self.coordinate_frame, "coordinate_frame"),
            )
        if not isinstance(self.metadata, Mapping):
            raise ContractError("ControlVolume.metadata must be a mapping.")
        object.__setattr__(self, "metadata", dict(self.metadata))
        if self.provenance is not None:
            object.__setattr__(
                self, "provenance", validate_non_empty_str(self.provenance, "provenance")
            )


@dataclass(frozen=True, slots=True)
class BoundaryFlux:
    """Boundary flux contribution with mutually exclusive integrated/density/vector modes."""

    boundary_id: str
    mode: FluxMode
    unit: str
    orientation_convention: str = "outward_positive"
    integrated_flux: float | None = None
    normal_flux_density: float | None = None
    flux_vector: tuple[float, ...] | None = None
    outward_normal: tuple[float, ...] | None = None
    area: float | None = None
    area_unit: str | None = None
    coordinate_frame: str | None = None
    normal_coordinate_frame: str | None = None
    provenance: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "boundary_id", validate_non_empty_str(self.boundary_id, "boundary_id")
        )
        if not isinstance(self.mode, FluxMode):
            try:
                object.__setattr__(self, "mode", FluxMode(self.mode))
            except ValueError as exc:
                raise ContractError(f"Unsupported flux mode: {self.mode!r}.") from exc
        object.__setattr__(self, "unit", validate_non_empty_str(self.unit, "unit"))
        object.__setattr__(
            self,
            "orientation_convention",
            validate_non_empty_str(self.orientation_convention, "orientation_convention"),
        )
        if self.orientation_convention != "outward_positive":
            raise ContractError(
                f"Unsupported orientation_convention {self.orientation_convention!r}; "
                "EVVE requires 'outward_positive'."
            )

        if self.area is not None:
            a = validate_finite_float(self.area, "area")
            if a <= 0.0:
                raise ContractError(f"BoundaryFlux.area must be > 0.0, got {a}.")
            object.__setattr__(self, "area", a)
            if self.area_unit is None:
                raise ContractError("BoundaryFlux.area_unit is required when area is provided.")
            object.__setattr__(
                self, "area_unit", validate_non_empty_str(self.area_unit, "area_unit")
            )

        if self.mode == FluxMode.INTEGRATED:
            if self.integrated_flux is None:
                raise ContractError("INTEGRATED flux mode requires integrated_flux.")
            if self.normal_flux_density is not None or self.flux_vector is not None:
                raise ContractError(
                    "INTEGRATED flux mode must not also specify density or vector fields."
                )
            object.__setattr__(
                self,
                "integrated_flux",
                validate_finite_float(self.integrated_flux, "integrated_flux"),
            )
        elif self.mode == FluxMode.NORMAL_DENSITY:
            if self.normal_flux_density is None or self.area is None:
                raise ContractError(
                    "NORMAL_DENSITY flux mode requires normal_flux_density, area, and area_unit."
                )
            if self.integrated_flux is not None or self.flux_vector is not None:
                raise ContractError(
                    "NORMAL_DENSITY flux mode must not also specify integrated_flux or flux_vector."
                )
            object.__setattr__(
                self,
                "normal_flux_density",
                validate_finite_float(self.normal_flux_density, "normal_flux_density"),
            )
        else:
            # VECTOR_DENSITY
            if self.flux_vector is None or self.outward_normal is None or self.area is None:
                raise ContractError(
                    "VECTOR_DENSITY flux mode requires flux_vector, "
                    "outward_normal, area, and area_unit."
                )
            if self.integrated_flux is not None or self.normal_flux_density is not None:
                raise ContractError(
                    "VECTOR_DENSITY flux mode must not also "
                    "specify integrated_flux or normal_flux_density."
                )
            if not isinstance(self.flux_vector, Sequence) or isinstance(
                self.flux_vector, (str, bytes)
            ):
                raise ContractError("flux_vector must be a sequence of finite floats.")
            if not isinstance(self.outward_normal, Sequence) or isinstance(
                self.outward_normal, (str, bytes)
            ):
                raise ContractError("outward_normal must be a sequence of finite floats.")
            if len(self.flux_vector) == 0 or len(self.flux_vector) > MAX_VECTOR_COMPONENTS:
                raise ContractError(f"flux_vector dimension must be 1..{MAX_VECTOR_COMPONENTS}.")
            if len(self.flux_vector) != len(self.outward_normal):
                raise ContractError(
                    f"Vector dimension mismatch: flux_vector ({len(self.flux_vector)}) "
                    f"vs outward_normal ({len(self.outward_normal)})."
                )
            object.__setattr__(
                self,
                "flux_vector",
                tuple(
                    validate_finite_float(v, f"flux_vector[{i}]")
                    for i, v in enumerate(self.flux_vector)
                ),
            )
            object.__setattr__(
                self,
                "outward_normal",
                tuple(
                    validate_finite_float(v, f"outward_normal[{i}]")
                    for i, v in enumerate(self.outward_normal)
                ),
            )

        for opt in ("coordinate_frame", "normal_coordinate_frame", "provenance"):
            val = getattr(self, opt)
            if val is not None:
                object.__setattr__(self, opt, validate_non_empty_str(val, opt))


@dataclass(frozen=True, slots=True)
class SourceTerm:
    """Volumetric source/sink contribution with mutually exclusive integrated/density modes."""

    source_id: str
    mode: SourceMode
    unit: str
    description: str
    integrated_rate: float | None = None
    source_density: float | None = None
    volume: float | None = None
    volume_unit: str | None = None
    provenance: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_id", validate_non_empty_str(self.source_id, "source_id"))
        if not isinstance(self.mode, SourceMode):
            try:
                object.__setattr__(self, "mode", SourceMode(self.mode))
            except ValueError as exc:
                raise ContractError(f"Unsupported source mode: {self.mode!r}.") from exc
        object.__setattr__(self, "unit", validate_non_empty_str(self.unit, "unit"))
        object.__setattr__(
            self, "description", validate_non_empty_str(self.description, "description")
        )

        if self.volume is not None:
            vol = validate_finite_float(self.volume, "volume")
            if vol <= 0.0:
                raise ContractError(f"SourceTerm.volume must be > 0.0, got {vol}.")
            object.__setattr__(self, "volume", vol)
            if self.volume_unit is None:
                raise ContractError("SourceTerm.volume_unit is required when volume is provided.")
            object.__setattr__(
                self, "volume_unit", validate_non_empty_str(self.volume_unit, "volume_unit")
            )

        if self.mode == SourceMode.INTEGRATED:
            if self.integrated_rate is None:
                raise ContractError("INTEGRATED source mode requires integrated_rate.")
            if self.source_density is not None:
                raise ContractError("INTEGRATED source mode must not also specify source_density.")
            object.__setattr__(
                self,
                "integrated_rate",
                validate_finite_float(self.integrated_rate, "integrated_rate"),
            )
        else:
            if self.source_density is None:
                raise ContractError("VOLUMETRIC_DENSITY source mode requires source_density.")
            if self.integrated_rate is not None:
                raise ContractError(
                    "VOLUMETRIC_DENSITY source mode must not also specify integrated_rate."
                )
            object.__setattr__(
                self,
                "source_density",
                validate_finite_float(self.source_density, "source_density"),
            )

        if self.provenance is not None:
            object.__setattr__(
                self, "provenance", validate_non_empty_str(self.provenance, "provenance")
            )


@dataclass(frozen=True, slots=True)
class StorageTerm:
    """Control-volume accumulation/depletion term."""

    mode: StorageMode
    unit: str
    definition: str
    storage_rate: float | None = None
    q_old: float | None = None
    q_new: float | None = None
    quantity_unit: str | None = None
    dt: float | None = None
    time_unit: str | None = None
    provenance: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mode, StorageMode):
            try:
                object.__setattr__(self, "mode", StorageMode(self.mode))
            except ValueError as exc:
                raise ContractError(f"Unsupported storage mode: {self.mode!r}.") from exc
        object.__setattr__(self, "unit", validate_non_empty_str(self.unit, "unit"))
        object.__setattr__(
            self, "definition", validate_non_empty_str(self.definition, "definition")
        )

        if self.mode == StorageMode.STEADY_ZERO:
            if self.storage_rate is not None and self.storage_rate != 0.0:
                raise ContractError(
                    "STEADY_ZERO storage mode requires storage_rate == 0.0 or None."
                )
            object.__setattr__(self, "storage_rate", 0.0)
        elif self.mode == StorageMode.EXPLICIT_RATE:
            if self.storage_rate is None:
                raise ContractError("EXPLICIT_RATE storage mode requires storage_rate.")
            if self.q_old is not None or self.q_new is not None or self.dt is not None:
                raise ContractError(
                    "EXPLICIT_RATE storage mode must not also specify backward-difference fields."
                )
            object.__setattr__(
                self, "storage_rate", validate_finite_float(self.storage_rate, "storage_rate")
            )
        else:
            # BACKWARD_DIFFERENCE
            if (
                self.q_old is None
                or self.q_new is None
                or self.quantity_unit is None
                or self.dt is None
                or self.time_unit is None
            ):
                raise ContractError(
                    "BACKWARD_DIFFERENCE storage mode requires "
                    "q_old, q_new, quantity_unit, dt, and time_unit."
                )
            if self.storage_rate is not None:
                raise ContractError(
                    "BACKWARD_DIFFERENCE storage mode must not also specify explicit storage_rate."
                )
            object.__setattr__(self, "q_old", validate_finite_float(self.q_old, "q_old"))
            object.__setattr__(self, "q_new", validate_finite_float(self.q_new, "q_new"))
            dt_val = validate_finite_float(self.dt, "dt")
            if dt_val <= 0.0:
                raise ContractError(f"StorageTerm.dt must be > 0.0, got {dt_val}.")
            object.__setattr__(self, "dt", dt_val)
            object.__setattr__(
                self, "quantity_unit", validate_non_empty_str(self.quantity_unit, "quantity_unit")
            )
            object.__setattr__(
                self, "time_unit", validate_non_empty_str(self.time_unit, "time_unit")
            )

        if self.provenance is not None:
            object.__setattr__(
                self, "provenance", validate_non_empty_str(self.provenance, "provenance")
            )


@dataclass(frozen=True, slots=True)
class ConservationPolicy:
    """Tolerance, normalization, and completeness policy for conservation auditing."""

    atol: float = 0.0
    rtol: float = 0.0
    normalization: BalanceNormalization = BalanceNormalization.MAX_ABS_TERM
    characteristic_rate: float | None = None
    allow_unit_conversion: bool = False
    require_all_boundaries: bool = True
    normal_unit_tol: float = 1e-6

    def __post_init__(self) -> None:
        for fname in ("atol", "rtol", "normal_unit_tol"):
            val = getattr(self, fname)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ToleranceError(f"{fname} must be a finite non-negative number.")
            fval = float(val)
            if not (fval >= 0.0) or fval == float("inf"):
                raise ToleranceError(f"{fname} must be finite and >= 0.0, got {val!r}.")
            object.__setattr__(self, fname, fval)

        if not isinstance(self.normalization, BalanceNormalization):
            try:
                object.__setattr__(self, "normalization", BalanceNormalization(self.normalization))
            except ValueError as exc:
                raise ToleranceError(
                    f"Unsupported balance normalization: {self.normalization!r}."
                ) from exc

        if self.characteristic_rate is not None:
            cr = validate_finite_float(self.characteristic_rate, "characteristic_rate")
            if cr <= 0.0:
                raise ToleranceError("characteristic_rate must be strictly positive (> 0.0).")
            object.__setattr__(self, "characteristic_rate", cr)
        elif self.normalization == BalanceNormalization.CHARACTERISTIC_RATE:
            raise ToleranceError(
                "characteristic_rate must be provided when normalization is 'characteristic_rate'."
            )


@dataclass(frozen=True, slots=True)
class ConservationCase:
    """Complete control-volume conservation audit case."""

    case_id: str
    case_name: str
    control_volume: ControlVolume
    boundary_fluxes: tuple[BoundaryFlux, ...]
    source_terms: tuple[SourceTerm, ...] = ()
    storage: StorageTerm | None = None
    policy: ConservationPolicy = field(default_factory=ConservationPolicy)
    description: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "case_id", validate_non_empty_str(self.case_id, "case_id"))
        object.__setattr__(self, "case_name", validate_non_empty_str(self.case_name, "case_name"))
        if not isinstance(self.boundary_fluxes, Sequence):
            raise ContractError("boundary_fluxes must be a sequence.")
        if len(self.boundary_fluxes) > MAX_BOUNDARIES:
            raise ResourceLimitError(
                f"boundary_fluxes count ({len(self.boundary_fluxes)}) exceeds {MAX_BOUNDARIES}."
            )
        object.__setattr__(self, "boundary_fluxes", tuple(self.boundary_fluxes))

        if not isinstance(self.source_terms, Sequence):
            raise ContractError("source_terms must be a sequence.")
        if len(self.source_terms) > MAX_SOURCE_TERMS:
            raise ResourceLimitError(
                f"source_terms count ({len(self.source_terms)}) exceeds {MAX_SOURCE_TERMS}."
            )
        object.__setattr__(self, "source_terms", tuple(self.source_terms))
        if self.description is not None:
            object.__setattr__(
                self, "description", validate_non_empty_str(self.description, "description")
            )


@dataclass(frozen=True, slots=True)
class ConservationDiagnostic:
    """Detailed conservation balance breakdown."""

    storage_rate: float
    total_outward_flux: float
    total_inward_flux: float
    net_boundary_flux: float
    total_positive_source: float
    total_negative_source: float
    net_source_rate: float
    conservation_residual: float
    absolute_imbalance: float
    normalization_scale: float | None
    normalized_imbalance: float | None
    boundary_count: int
    source_count: int
    missing_boundaries: tuple[str, ...]
    unit_conversions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnostic to deterministic dictionary."""
        return {
            "storage_rate": self.storage_rate,
            "total_outward_flux": self.total_outward_flux,
            "total_inward_flux": self.total_inward_flux,
            "net_boundary_flux": self.net_boundary_flux,
            "total_positive_source": self.total_positive_source,
            "total_negative_source": self.total_negative_source,
            "net_source_rate": self.net_source_rate,
            "conservation_residual": self.conservation_residual,
            "absolute_imbalance": self.absolute_imbalance,
            "normalization_scale": self.normalization_scale,
            "normalized_imbalance": self.normalized_imbalance,
            "boundary_count": self.boundary_count,
            "source_count": self.source_count,
            "missing_boundaries": list(self.missing_boundaries),
            "unit_conversions": list(self.unit_conversions),
        }


@dataclass(frozen=True, slots=True)
class PhysicalConsistencyResult:
    """Result of physical and geometric consistency checks on a conservation case."""

    consistent: bool
    checks_passed: tuple[str, ...]
    issues: tuple[str, ...]
    warnings: tuple[VerificationWarning, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {
            "consistent": self.consistent,
            "checks_passed": list(self.checks_passed),
            "issues": list(self.issues),
            "warnings": [w.to_dict() for w in self.warnings],
        }


@dataclass(frozen=True, slots=True)
class ConservationResult:
    """Structured result of a control-volume conservation audit."""

    case_id: str
    case_name: str
    conserved_quantity: str
    cv_id: str
    steady_state: bool
    rate_unit: str
    classification: ResultClassification
    diagnostic: ConservationDiagnostic | None
    consistency: PhysicalConsistencyResult | None
    assumptions: tuple[NumericalAssumption, ...] = ()
    warnings: tuple[VerificationWarning, ...] = ()
    error_code: str | None = None
    error_message: str | None = None
    evidence_digest: str | None = None
