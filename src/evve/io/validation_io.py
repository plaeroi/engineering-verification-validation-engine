"""Strict versioned JSON input parsers for EVVE v0.4.0 uncertainty and validation."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from evve.contracts.validation import (
    CovarianceMatrix,
    DistributionType,
    EvaluationType,
    ExperimentalObservation,
    MeasurementModelId,
    SamplingMethod,
    SimulationPrediction,
    UncertaintyComponent,
    ValidationCase,
    ValidationCondition,
    ValidationPolicy,
)
from evve.exceptions import ContractError
from evve.io.safety import safe_read_json_file

VALIDATION_SCHEMA_VERSION: str = "4.0"

_TYPE_A_KEYS = frozenset({"schema_version", "observations", "unit", "autocorrelated", "extensions"})
_BUDGET_KEYS = frozenset(
    {
        "schema_version",
        "quantity_name",
        "components",
        "target_unit",
        "allow_unit_conversion",
        "covariance",
        "coverage_factor",
        "extensions",
    }
)
_COMP_KEYS = frozenset(
    {
        "component_id",
        "evaluation_type",
        "distribution",
        "standard_uncertainty",
        "unit",
        "sensitivity",
        "correlated",
        "degrees_of_freedom",
        "provenance",
    }
)
_COV_KEYS = frozenset({"variable_names", "matrix", "unit", "psd_tol"})
_PROP_KEYS = frozenset(
    {
        "schema_version",
        "model_id",
        "values",
        "uncertainties",
        "covariance",
        "sensitivities",
        "weights",
        "input_units",
        "output_unit",
        "coverage_factor",
        "extensions",
    }
)
_VAL_ROOT_KEYS = frozenset(
    {
        "schema_version",
        "case_id",
        "case_name",
        "description",
        "observations",
        "predictions",
        "policy",
        "extensions",
    }
)
_OBS_KEYS = frozenset(
    {
        "observation_id",
        "quantity_name",
        "value",
        "unit",
        "sampling_method",
        "conditions",
        "standard_uncertainty",
        "uncertainty_components",
        "measurement_method",
        "instrument_id",
        "calibration_reference",
        "provenance",
    }
)
_PRED_KEYS = frozenset(
    {
        "prediction_id",
        "quantity_name",
        "value",
        "unit",
        "sampling_method",
        "conditions",
        "numerical_uncertainty",
        "model_uncertainty",
        "solver_metadata",
        "provenance",
    }
)
_COND_KEYS = frozenset(
    {
        "independent_vars",
        "coordinate_frame",
        "configuration_id",
        "operating_regime",
        "environmental",
    }
)
_POLICY_KEYS = frozenset(
    {
        "abs_discrepancy_tol",
        "rel_discrepancy_tol",
        "max_standardized_discrepancy",
        "coverage_factor",
        "require_uncertainty",
        "allow_unit_conversion",
        "condition_atol",
        "require_same_frame",
        "prediction_observation_cov",
    }
)


def _check_keys(obj: Any, allowed: frozenset[str], context: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ContractError(f"{context} must be a JSON object, got {type(obj).__name__}.")
    unknown = sorted(set(obj.keys()) - allowed)
    if unknown:
        raise ContractError(
            f"Unknown key(s) in {context}: {unknown}.",
            details={"context": context, "unknown_keys": unknown},
        )
    return obj


def _check_schema(obj: Mapping[str, Any], context: str) -> None:
    sv = obj.get("schema_version")
    if sv != VALIDATION_SCHEMA_VERSION:
        raise ContractError(
            f"Unsupported {context} schema_version: {sv!r} "
            f"(expected {VALIDATION_SCHEMA_VERSION!r}).",
            details={"schema_version": sv},
        )


def _parse_component(raw: Any, context: str) -> UncertaintyComponent:
    obj = _check_keys(raw, _COMP_KEYS, context)
    for req in ("component_id", "evaluation_type", "distribution", "standard_uncertainty", "unit"):
        if req not in obj:
            raise ContractError(f"{context} missing required field '{req}'.")
    return UncertaintyComponent(
        component_id=obj["component_id"],
        evaluation_type=EvaluationType(obj["evaluation_type"]),
        distribution=DistributionType(obj["distribution"]),
        standard_uncertainty=obj["standard_uncertainty"],
        unit=obj["unit"],
        sensitivity=obj.get("sensitivity", 1.0),
        correlated=bool(obj.get("correlated", False)),
        degrees_of_freedom=obj.get("degrees_of_freedom"),
        provenance=obj.get("provenance"),
    )


def _parse_covariance(raw: Any) -> CovarianceMatrix:
    obj = _check_keys(raw, _COV_KEYS, "covariance")
    for req in ("variable_names", "matrix"):
        if req not in obj:
            raise ContractError(f"covariance missing required field '{req}'.")
    return CovarianceMatrix(
        variable_names=tuple(obj["variable_names"]),
        matrix=tuple(tuple(r) for r in obj["matrix"]),
        unit=obj.get("unit", "1"),
        psd_tol=obj.get("psd_tol", 1e-12),
    )


def _parse_condition(raw: Any, context: str) -> ValidationCondition:
    obj = _check_keys(raw, _COND_KEYS, context)
    iv_raw = obj.get("independent_vars", {})
    if not isinstance(iv_raw, Mapping):
        raise ContractError(f"{context}.independent_vars must be a mapping.")
    iv = {k: (v[0], v[1]) for k, v in iv_raw.items()}
    return ValidationCondition(
        independent_vars=iv,
        coordinate_frame=obj.get("coordinate_frame"),
        configuration_id=obj.get("configuration_id"),
        operating_regime=obj.get("operating_regime"),
        environmental=obj.get("environmental", {}),
    )


def load_type_a_input(path: Path) -> tuple[list[float], str, bool]:
    """Load Type A repeated-measurement JSON input."""
    root = _check_keys(safe_read_json_file(path), _TYPE_A_KEYS, "type_a")
    _check_schema(root, "type_a")
    if "observations" not in root:
        raise ContractError("type_a input missing 'observations'.")
    return (
        list(root["observations"]),
        str(root.get("unit", "1")),
        bool(root.get("autocorrelated", False)),
    )


def load_budget_input(path: Path) -> dict[str, Any]:
    """Load uncertainty budget JSON input."""
    root = _check_keys(safe_read_json_file(path), _BUDGET_KEYS, "budget")
    _check_schema(root, "budget")
    for req in ("quantity_name", "components"):
        if req not in root:
            raise ContractError(f"budget input missing '{req}'.")
    comps = tuple(_parse_component(c, f"components[{i}]") for i, c in enumerate(root["components"]))
    cov = _parse_covariance(root["covariance"]) if root.get("covariance") is not None else None
    return {
        "quantity_name": root["quantity_name"],
        "components": comps,
        "target_unit": root.get("target_unit"),
        "allow_unit_conversion": bool(root.get("allow_unit_conversion", False)),
        "covariance": cov,
        "coverage_factor": root.get("coverage_factor"),
    }


def load_propagation_input(path: Path) -> dict[str, Any]:
    """Load uncertainty propagation JSON input."""
    root = _check_keys(safe_read_json_file(path), _PROP_KEYS, "propagation")
    _check_schema(root, "propagation")
    for req in ("model_id", "values"):
        if req not in root:
            raise ContractError(f"propagation input missing '{req}'.")
    cov = _parse_covariance(root["covariance"]) if root.get("covariance") is not None else None
    return {
        "model_id": MeasurementModelId(root["model_id"]),
        "values": list(root["values"]),
        "uncertainties": root.get("uncertainties"),
        "covariance": cov,
        "sensitivities": root.get("sensitivities"),
        "weights": root.get("weights"),
        "input_units": root.get("input_units"),
        "output_unit": root.get("output_unit", "1"),
        "coverage_factor": root.get("coverage_factor"),
    }


def parse_validation_case(data: Any) -> ValidationCase:
    """Parse and strictly validate a schema 4.0 validation case dictionary."""
    root = _check_keys(data, _VAL_ROOT_KEYS, "validation_root")
    _check_schema(root, "validation")
    for req in ("case_id", "case_name", "observations", "predictions"):
        if req not in root:
            raise ContractError(f"validation case missing required field '{req}'.")

    obs_list: list[ExperimentalObservation] = []
    for i, item in enumerate(root["observations"]):
        o = _check_keys(item, _OBS_KEYS, f"observations[{i}]")
        for req in ("observation_id", "quantity_name", "value", "unit"):
            if req not in o:
                raise ContractError(f"observations[{i}] missing '{req}'.")
        cond = _parse_condition(o.get("conditions", {}), f"observations[{i}].conditions")
        comps = tuple(
            _parse_component(c, f"observations[{i}].uncertainty_components[{j}]")
            for j, c in enumerate(o.get("uncertainty_components", []))
        )
        obs_list.append(
            ExperimentalObservation(
                observation_id=o["observation_id"],
                quantity_name=o["quantity_name"],
                value=o["value"],
                unit=o["unit"],
                sampling_method=SamplingMethod(o.get("sampling_method", "pointwise")),
                conditions=cond,
                standard_uncertainty=o.get("standard_uncertainty"),
                uncertainty_components=comps,
                measurement_method=o.get("measurement_method"),
                instrument_id=o.get("instrument_id"),
                calibration_reference=o.get("calibration_reference"),
                provenance=o.get("provenance"),
            )
        )

    pred_list: list[SimulationPrediction] = []
    for i, item in enumerate(root["predictions"]):
        p = _check_keys(item, _PRED_KEYS, f"predictions[{i}]")
        for req in ("prediction_id", "quantity_name", "value", "unit"):
            if req not in p:
                raise ContractError(f"predictions[{i}] missing '{req}'.")
        cond = _parse_condition(p.get("conditions", {}), f"predictions[{i}].conditions")
        pred_list.append(
            SimulationPrediction(
                prediction_id=p["prediction_id"],
                quantity_name=p["quantity_name"],
                value=p["value"],
                unit=p["unit"],
                sampling_method=SamplingMethod(p.get("sampling_method", "pointwise")),
                conditions=cond,
                numerical_uncertainty=p.get("numerical_uncertainty"),
                model_uncertainty=p.get("model_uncertainty"),
                solver_metadata=p.get("solver_metadata", {}),
                provenance=p.get("provenance"),
            )
        )

    pol_obj = _check_keys(root.get("policy", {}), _POLICY_KEYS, "policy")
    policy = ValidationPolicy(
        abs_discrepancy_tol=pol_obj.get("abs_discrepancy_tol"),
        rel_discrepancy_tol=pol_obj.get("rel_discrepancy_tol"),
        max_standardized_discrepancy=pol_obj.get("max_standardized_discrepancy"),
        coverage_factor=pol_obj.get("coverage_factor"),
        require_uncertainty=bool(pol_obj.get("require_uncertainty", False)),
        allow_unit_conversion=bool(pol_obj.get("allow_unit_conversion", False)),
        condition_atol=pol_obj.get("condition_atol", 0.0),
        require_same_frame=bool(pol_obj.get("require_same_frame", True)),
        prediction_observation_cov=pol_obj.get("prediction_observation_cov"),
    )

    return ValidationCase(
        case_id=root["case_id"],
        case_name=root["case_name"],
        observations=tuple(obs_list),
        predictions=tuple(pred_list),
        policy=policy,
        description=root.get("description"),
    )


def load_validation_case(path: Path, *, base_dir: Path | None = None) -> ValidationCase:
    """Safely read and parse a schema 4.0 validation case JSON file."""
    return parse_validation_case(safe_read_json_file(path, base_dir=base_dir))
