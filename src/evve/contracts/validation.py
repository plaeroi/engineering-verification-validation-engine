"""Experimental validation, measurement uncertainty, and propagation contracts for EVVE v0.4.0."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from evve.contracts._enums import StringEnum
from evve.contracts._validators import validate_finite_float, validate_non_empty_str
from evve.contracts.convergence import NumericalAssumption, VerificationWarning
from evve.contracts.results import ResultClassification
from evve.exceptions import ContractError, ResourceLimitError, ToleranceError

MAX_OBSERVATIONS: int = 10_000
MAX_REPETITIONS: int = 10_000
MAX_UNCERTAINTY_COMPONENTS: int = 256
MAX_COVARIANCE_DIM: int = 64


class EvaluationType(StringEnum):
    """Metrology uncertainty evaluation method."""

    TYPE_A = "type_a"
    TYPE_B = "type_b"
    COMBINED = "combined"


class DistributionType(StringEnum):
    """Declared probability distribution models for Type B / Type A uncertainty."""

    NORMAL = "normal"
    UNIFORM = "uniform"
    TRIANGULAR = "triangular"
    EMPIRICAL_MEAN = "empirical_mean"


class SamplingMethod(StringEnum):
    """Spatial/temporal sampling definition for observations and predictions."""

    POINTWISE = "pointwise"
    SPATIAL_AVERAGE = "spatial_average"
    TIME_AVERAGE = "time_average"
    INTEGRAL = "integral"


class MeasurementModelId(StringEnum):
    """Trusted built-in measurement models for first-order uncertainty propagation."""

    SUM = "sum"
    DIFFERENCE = "difference"
    PRODUCT = "product"
    RATIO = "ratio"
    LINEAR_COMBINATION = "linear_combination"
    EXPLICIT_SENSITIVITIES = "explicit_sensitivities"


@dataclass(frozen=True, slots=True)
class UncertaintyComponent:
    """Single uncertainty component in a measurement or prediction budget."""

    component_id: str
    evaluation_type: EvaluationType
    distribution: DistributionType
    standard_uncertainty: float
    unit: str
    sensitivity: float = 1.0
    correlated: bool = False
    degrees_of_freedom: int | None = None
    provenance: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "component_id", validate_non_empty_str(self.component_id, "component_id")
        )
        if not isinstance(self.evaluation_type, EvaluationType):
            object.__setattr__(self, "evaluation_type", EvaluationType(self.evaluation_type))
        if not isinstance(self.distribution, DistributionType):
            object.__setattr__(self, "distribution", DistributionType(self.distribution))
        u = validate_finite_float(self.standard_uncertainty, "standard_uncertainty")
        if u < 0.0:
            raise ContractError(f"standard_uncertainty must be >= 0.0, got {u}.")
        object.__setattr__(self, "standard_uncertainty", u)
        object.__setattr__(self, "unit", validate_non_empty_str(self.unit, "unit"))
        object.__setattr__(
            self, "sensitivity", validate_finite_float(self.sensitivity, "sensitivity")
        )
        if self.degrees_of_freedom is not None:
            if isinstance(self.degrees_of_freedom, bool) or not isinstance(
                self.degrees_of_freedom, int
            ):
                raise ContractError("degrees_of_freedom must be an integer.")
            if self.degrees_of_freedom < 1:
                raise ContractError("degrees_of_freedom must be >= 1.")
        if self.provenance is not None:
            object.__setattr__(
                self, "provenance", validate_non_empty_str(self.provenance, "provenance")
            )


@dataclass(frozen=True, slots=True)
class UncertaintyBudgetEntry:
    """Single row of an evaluated uncertainty budget."""

    component_id: str
    evaluation_type: str
    distribution: str
    standard_uncertainty: float
    unit: str
    sensitivity: float
    variance_contribution: float
    correlation_assumption: str
    degrees_of_freedom: int | None
    provenance: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {
            "component_id": self.component_id,
            "evaluation_type": self.evaluation_type,
            "distribution": self.distribution,
            "standard_uncertainty": self.standard_uncertainty,
            "unit": self.unit,
            "sensitivity": self.sensitivity,
            "variance_contribution": self.variance_contribution,
            "correlation_assumption": self.correlation_assumption,
            "degrees_of_freedom": self.degrees_of_freedom,
            "provenance": self.provenance,
        }


@dataclass(frozen=True, slots=True)
class UncertaintyBudget:
    """Evaluated uncertainty budget with combined and optional expanded uncertainty."""

    quantity_name: str
    unit: str
    entries: tuple[UncertaintyBudgetEntry, ...]
    combined_standard_uncertainty: float
    coverage_factor: float | None = None
    expanded_uncertainty: float | None = None
    correlated: bool = False
    assumptions: tuple[NumericalAssumption, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {
            "quantity_name": self.quantity_name,
            "unit": self.unit,
            "entries": [e.to_dict() for e in self.entries],
            "combined_standard_uncertainty": self.combined_standard_uncertainty,
            "coverage_factor": self.coverage_factor,
            "expanded_uncertainty": self.expanded_uncertainty,
            "correlated": self.correlated,
            "assumptions": [a.to_dict() for a in self.assumptions],
        }


@dataclass(frozen=True, slots=True)
class CovarianceMatrix:
    """Validated symmetric positive-semidefinite covariance matrix."""

    variable_names: tuple[str, ...]
    matrix: tuple[tuple[float, ...], ...]
    unit: str = "1"
    psd_tol: float = 1e-12

    def __post_init__(self) -> None:
        if not isinstance(self.variable_names, Sequence) or isinstance(
            self.variable_names, (str, bytes)
        ):
            raise ContractError("variable_names must be a sequence of strings.")
        n = len(self.variable_names)
        if n == 0:
            raise ContractError("CovarianceMatrix must have at least 1 variable.")
        if n > MAX_COVARIANCE_DIM:
            raise ResourceLimitError(
                f"CovarianceMatrix dimension ({n}) exceeds maximum {MAX_COVARIANCE_DIM}."
            )
        names = tuple(
            validate_non_empty_str(name, f"variable_names[{i}]")
            for i, name in enumerate(self.variable_names)
        )
        if len(set(names)) != n:
            raise ContractError("CovarianceMatrix.variable_names must be unique.")
        object.__setattr__(self, "variable_names", names)
        object.__setattr__(self, "unit", validate_non_empty_str(self.unit, "unit"))

        if not isinstance(self.matrix, Sequence) or len(self.matrix) != n:
            raise ContractError(f"CovarianceMatrix must have {n} rows.")
        rows: list[tuple[float, ...]] = []
        for i, row in enumerate(self.matrix):
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != n:
                raise ContractError(f"CovarianceMatrix row {i} must have length {n}.")
            rows.append(
                tuple(validate_finite_float(val, f"matrix[{i}][{j}]") for j, val in enumerate(row))
            )
        object.__setattr__(self, "matrix", tuple(rows))


@dataclass(frozen=True, slots=True)
class TypeAUncertaintyResult:
    """Result of Type A repeated-measurement uncertainty evaluation."""

    sample_count: int
    mean: float
    sample_std: float
    standard_uncertainty_mean: float
    unit: str
    degrees_of_freedom: int
    assumptions: tuple[NumericalAssumption, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {
            "sample_count": self.sample_count,
            "mean": self.mean,
            "sample_std": self.sample_std,
            "standard_uncertainty_mean": self.standard_uncertainty_mean,
            "unit": self.unit,
            "degrees_of_freedom": self.degrees_of_freedom,
            "assumptions": [a.to_dict() for a in self.assumptions],
        }


@dataclass(frozen=True, slots=True)
class TypeBUncertaintyResult:
    """Result of Type B distribution-based uncertainty evaluation."""

    distribution: DistributionType
    parameter: float
    standard_uncertainty: float
    unit: str
    assumptions: tuple[NumericalAssumption, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {
            "distribution": self.distribution.value,
            "parameter": self.parameter,
            "standard_uncertainty": self.standard_uncertainty,
            "unit": self.unit,
            "assumptions": [a.to_dict() for a in self.assumptions],
        }


@dataclass(frozen=True, slots=True)
class UncertaintyPropagationResult:
    """Result of first-order uncertainty propagation."""

    model_id: str
    output_value: float
    combined_standard_uncertainty: float
    combined_variance: float
    output_unit: str
    sensitivities: tuple[float, ...]
    coverage_factor: float | None = None
    expanded_uncertainty: float | None = None
    assumptions: tuple[NumericalAssumption, ...] = ()
    warnings: tuple[VerificationWarning, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {
            "model_id": self.model_id,
            "output_value": self.output_value,
            "combined_standard_uncertainty": self.combined_standard_uncertainty,
            "combined_variance": self.combined_variance,
            "output_unit": self.output_unit,
            "sensitivities": list(self.sensitivities),
            "coverage_factor": self.coverage_factor,
            "expanded_uncertainty": self.expanded_uncertainty,
            "assumptions": [a.to_dict() for a in self.assumptions],
            "warnings": [w.to_dict() for w in self.warnings],
        }


@dataclass(frozen=True, slots=True)
class ValidationCondition:
    """Extensible operating and environmental condition contract."""

    independent_vars: Mapping[str, tuple[float, str]] = field(default_factory=dict)
    coordinate_frame: str | None = None
    configuration_id: str | None = None
    operating_regime: str | None = None
    environmental: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.independent_vars, Mapping):
            raise ContractError("independent_vars must be a mapping.")
        validated_vars: dict[str, tuple[float, str]] = {}
        for k, pair in self.independent_vars.items():
            key = validate_non_empty_str(k, "independent_var_name")
            if not isinstance(pair, Sequence) or isinstance(pair, (str, bytes)) or len(pair) != 2:
                raise ContractError(f"independent_vars[{key!r}] must be (value, unit).")
            val = validate_finite_float(pair[0], f"independent_vars[{key}].value")
            unit = validate_non_empty_str(pair[1], f"independent_vars[{key}].unit")
            validated_vars[key] = (val, unit)
        object.__setattr__(self, "independent_vars", validated_vars)

        for opt in ("coordinate_frame", "configuration_id", "operating_regime"):
            val = getattr(self, opt)
            if val is not None:
                object.__setattr__(self, opt, validate_non_empty_str(val, opt))
        if not isinstance(self.environmental, Mapping):
            raise ContractError("environmental must be a mapping.")
        object.__setattr__(self, "environmental", dict(self.environmental))


@dataclass(frozen=True, slots=True)
class ExperimentalObservation:
    """Single experimental observation with optional uncertainty and provenance."""

    observation_id: str
    quantity_name: str
    value: float
    unit: str
    sampling_method: SamplingMethod = SamplingMethod.POINTWISE
    conditions: ValidationCondition = field(default_factory=ValidationCondition)
    standard_uncertainty: float | None = None
    uncertainty_components: tuple[UncertaintyComponent, ...] = ()
    measurement_method: str | None = None
    instrument_id: str | None = None
    calibration_reference: str | None = None
    provenance: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "observation_id",
            validate_non_empty_str(self.observation_id, "observation_id"),
        )
        object.__setattr__(
            self, "quantity_name", validate_non_empty_str(self.quantity_name, "quantity_name")
        )
        object.__setattr__(self, "value", validate_finite_float(self.value, "value"))
        object.__setattr__(self, "unit", validate_non_empty_str(self.unit, "unit"))
        if not isinstance(self.sampling_method, SamplingMethod):
            object.__setattr__(self, "sampling_method", SamplingMethod(self.sampling_method))
        if self.standard_uncertainty is not None:
            u = validate_finite_float(self.standard_uncertainty, "standard_uncertainty")
            if u < 0.0:
                raise ContractError("standard_uncertainty must be >= 0.0.")
            object.__setattr__(self, "standard_uncertainty", u)
        if len(self.uncertainty_components) > MAX_UNCERTAINTY_COMPONENTS:
            raise ResourceLimitError("Too many uncertainty components.")
        object.__setattr__(self, "uncertainty_components", tuple(self.uncertainty_components))
        for opt in ("measurement_method", "instrument_id", "calibration_reference", "provenance"):
            val = getattr(self, opt)
            if val is not None:
                object.__setattr__(self, opt, validate_non_empty_str(val, opt))


@dataclass(frozen=True, slots=True)
class SimulationPrediction:
    """Single simulation prediction with optional numerical and model uncertainties."""

    prediction_id: str
    quantity_name: str
    value: float
    unit: str
    sampling_method: SamplingMethod = SamplingMethod.POINTWISE
    conditions: ValidationCondition = field(default_factory=ValidationCondition)
    numerical_uncertainty: float | None = None
    model_uncertainty: float | None = None
    solver_metadata: Mapping[str, Any] = field(default_factory=dict)
    provenance: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "prediction_id", validate_non_empty_str(self.prediction_id, "prediction_id")
        )
        object.__setattr__(
            self, "quantity_name", validate_non_empty_str(self.quantity_name, "quantity_name")
        )
        object.__setattr__(self, "value", validate_finite_float(self.value, "value"))
        object.__setattr__(self, "unit", validate_non_empty_str(self.unit, "unit"))
        if not isinstance(self.sampling_method, SamplingMethod):
            object.__setattr__(self, "sampling_method", SamplingMethod(self.sampling_method))
        for fname in ("numerical_uncertainty", "model_uncertainty"):
            val = getattr(self, fname)
            if val is not None:
                u = validate_finite_float(val, fname)
                if u < 0.0:
                    raise ContractError(f"{fname} must be >= 0.0.")
                object.__setattr__(self, fname, u)
        if not isinstance(self.solver_metadata, Mapping):
            raise ContractError("solver_metadata must be a mapping.")
        object.__setattr__(self, "solver_metadata", dict(self.solver_metadata))
        if self.provenance is not None:
            object.__setattr__(
                self, "provenance", validate_non_empty_str(self.provenance, "provenance")
            )


@dataclass(frozen=True, slots=True)
class ValidationPolicy:
    """Explicit acceptance, alignment, and uncertainty policy for model-to-experiment comparison."""

    abs_discrepancy_tol: float | None = None
    rel_discrepancy_tol: float | None = None
    max_standardized_discrepancy: float | None = None
    coverage_factor: float | None = None
    require_uncertainty: bool = False
    allow_unit_conversion: bool = False
    condition_atol: float = 0.0
    require_same_frame: bool = True
    prediction_observation_cov: float | None = None

    def __post_init__(self) -> None:
        for fname in (
            "abs_discrepancy_tol",
            "rel_discrepancy_tol",
            "max_standardized_discrepancy",
        ):
            val = getattr(self, fname)
            if val is not None:
                fval = validate_finite_float(val, fname)
                if fval < 0.0:
                    raise ToleranceError(f"{fname} must be >= 0.0.")
                object.__setattr__(self, fname, fval)
        if self.coverage_factor is not None:
            k = validate_finite_float(self.coverage_factor, "coverage_factor")
            if k <= 0.0:
                raise ToleranceError("coverage_factor must be > 0.0.")
            object.__setattr__(self, "coverage_factor", k)
        catol = validate_finite_float(self.condition_atol, "condition_atol")
        if catol < 0.0:
            raise ToleranceError("condition_atol must be >= 0.0.")
        object.__setattr__(self, "condition_atol", catol)
        if self.prediction_observation_cov is not None:
            object.__setattr__(
                self,
                "prediction_observation_cov",
                validate_finite_float(
                    self.prediction_observation_cov, "prediction_observation_cov"
                ),
            )


@dataclass(frozen=True, slots=True)
class ValidationCase:
    """Complete model-to-experiment validation case."""

    case_id: str
    case_name: str
    observations: tuple[ExperimentalObservation, ...]
    predictions: tuple[SimulationPrediction, ...]
    policy: ValidationPolicy = field(default_factory=ValidationPolicy)
    description: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "case_id", validate_non_empty_str(self.case_id, "case_id"))
        object.__setattr__(self, "case_name", validate_non_empty_str(self.case_name, "case_name"))
        if len(self.observations) == 0 or len(self.predictions) == 0:
            raise ContractError("ValidationCase requires non-empty observations and predictions.")
        if len(self.observations) > MAX_OBSERVATIONS or len(self.predictions) > MAX_OBSERVATIONS:
            raise ResourceLimitError(
                f"ValidationCase observation/prediction count exceeds {MAX_OBSERVATIONS}."
            )
        object.__setattr__(self, "observations", tuple(self.observations))
        object.__setattr__(self, "predictions", tuple(self.predictions))
        if self.description is not None:
            object.__setattr__(
                self, "description", validate_non_empty_str(self.description, "description")
            )


@dataclass(frozen=True, slots=True)
class PointwiseValidationMetric:
    """Pointwise discrepancy d = prediction - observation and standardized z."""

    observation_id: str
    prediction_id: str
    prediction_value: float
    observation_value: float
    discrepancy: float
    abs_discrepancy: float
    relative_discrepancy: float | None
    combined_uncertainty: float | None
    standardized_discrepancy: float | None
    unit: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {
            "observation_id": self.observation_id,
            "prediction_id": self.prediction_id,
            "prediction_value": self.prediction_value,
            "observation_value": self.observation_value,
            "discrepancy": self.discrepancy,
            "abs_discrepancy": self.abs_discrepancy,
            "relative_discrepancy": self.relative_discrepancy,
            "combined_uncertainty": self.combined_uncertainty,
            "standardized_discrepancy": self.standardized_discrepancy,
            "unit": self.unit,
        }


@dataclass(frozen=True, slots=True)
class ValidationMetricSummary:
    """Aggregate validation discrepancy metrics across aligned pairs."""

    pair_count: int
    mean_signed_discrepancy: float
    mean_abs_discrepancy: float
    rms_discrepancy: float
    max_abs_discrepancy: float
    max_relative_discrepancy: float | None
    max_abs_standardized_discrepancy: float | None
    unit: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic dictionary."""
        return {
            "pair_count": self.pair_count,
            "mean_signed_discrepancy": self.mean_signed_discrepancy,
            "mean_abs_discrepancy": self.mean_abs_discrepancy,
            "rms_discrepancy": self.rms_discrepancy,
            "max_abs_discrepancy": self.max_abs_discrepancy,
            "max_relative_discrepancy": self.max_relative_discrepancy,
            "max_abs_standardized_discrepancy": self.max_abs_standardized_discrepancy,
            "unit": self.unit,
        }


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Structured result of an experimental validation comparison."""

    case_id: str
    case_name: str
    quantity_name: str
    unit: str
    classification: ResultClassification
    summary: ValidationMetricSummary | None
    pointwise: tuple[PointwiseValidationMetric, ...]
    assumptions: tuple[NumericalAssumption, ...] = ()
    warnings: tuple[VerificationWarning, ...] = ()
    error_code: str | None = None
    error_message: str | None = None
    evidence_digest: str | None = None
