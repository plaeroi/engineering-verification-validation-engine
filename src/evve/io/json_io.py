"""Strict versioned JSON input schema parser for EVVE verification cases."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from evve.contracts.cases import (
    ComparisonPolicy,
    VerificationCase,
    VerificationCategory,
)
from evve.contracts.datasets import VerificationDataset
from evve.contracts.references import AnalyticalReferenceSpec
from evve.contracts.tolerances import (
    ComparisonMode,
    TolerancePolicy,
    ZeroReferencePolicy,
)
from evve.exceptions import ContractError
from evve.io.safety import safe_read_json_file

CASE_SCHEMA_VERSION: str = "1.0"

_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "case_id",
        "case_name",
        "category",
        "description",
        "candidate",
        "analytical_reference",
        "reference_dataset",
        "tolerance_policy",
        "comparison_policy",
        "required_evidence",
        "extensions",
    }
)
_DATASET_KEYS = frozenset(
    {
        "dataset_id",
        "independent",
        "dependent",
        "independent_unit",
        "dependent_unit",
        "independent_name",
        "dependent_name",
        "coordinate_frame",
        "component_labels",
        "metadata",
        "source_digest",
        "allow_duplicates",
        "require_sorted",
    }
)
_ANALYTICAL_KEYS = frozenset(
    {
        "reference_id",
        "parameters",
        "independent_unit",
        "output_unit",
        "output_quantity",
        "domain_min",
        "domain_max",
        "coordinate_frame",
        "assumptions",
        "provenance",
    }
)
_TOLERANCE_KEYS = frozenset(
    {
        "mode",
        "atol",
        "rtol",
        "alignment_atol",
        "zero_reference_policy",
        "reference_scale",
    }
)
_COMPARISON_KEYS = frozenset(
    {
        "allow_unit_conversion",
        "require_same_frame",
        "allow_duplicate_coordinates",
        "require_sorted_coordinates",
    }
)


def _reject_unknown_keys(obj: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = sorted(set(obj.keys()) - allowed)
    if unknown:
        raise ContractError(
            f"Unknown key(s) in {context}: {unknown}.",
            details={"context": context, "unknown_keys": unknown},
        )


def _require_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{context} must be a JSON object, got {type(value).__name__}.")
    return value


def _parse_dataset(raw: Any, context: str) -> VerificationDataset:
    obj = _require_mapping(raw, context)
    _reject_unknown_keys(obj, _DATASET_KEYS, context)

    for req in ("dataset_id", "independent", "dependent", "independent_unit", "dependent_unit"):
        if req not in obj:
            raise ContractError(f"{context} missing required field '{req}'.")

    comp_labels_raw = obj.get("component_labels")
    comp_labels = tuple(comp_labels_raw) if comp_labels_raw is not None else None

    return VerificationDataset(
        dataset_id=obj["dataset_id"],
        independent=obj["independent"],
        dependent=obj["dependent"],
        independent_unit=obj["independent_unit"],
        dependent_unit=obj["dependent_unit"],
        independent_name=obj.get("independent_name", "x"),
        dependent_name=obj.get("dependent_name", "y"),
        coordinate_frame=obj.get("coordinate_frame"),
        component_labels=comp_labels,
        metadata=obj.get("metadata", {}),
        source_digest=obj.get("source_digest"),
        allow_duplicates=bool(obj.get("allow_duplicates", False)),
        require_sorted=bool(obj.get("require_sorted", False)),
    )


def _parse_analytical_ref(raw: Any) -> AnalyticalReferenceSpec:
    obj = _require_mapping(raw, "analytical_reference")
    _reject_unknown_keys(obj, _ANALYTICAL_KEYS, "analytical_reference")
    if "reference_id" not in obj:
        raise ContractError("analytical_reference missing required field 'reference_id'.")
    assumptions_raw = obj.get("assumptions", [])
    if not isinstance(assumptions_raw, list):
        raise ContractError("analytical_reference.assumptions must be a list of strings.")
    return AnalyticalReferenceSpec(
        reference_id=obj["reference_id"],
        parameters=obj.get("parameters", {}),
        independent_unit=obj.get("independent_unit", "1"),
        output_unit=obj.get("output_unit", "1"),
        output_quantity=obj.get("output_quantity", "y"),
        domain_min=obj.get("domain_min"),
        domain_max=obj.get("domain_max"),
        coordinate_frame=obj.get("coordinate_frame"),
        assumptions=tuple(assumptions_raw),
        provenance=obj.get("provenance"),
    )


def _parse_tolerance_policy(raw: Any) -> TolerancePolicy:
    obj = _require_mapping(raw, "tolerance_policy")
    _reject_unknown_keys(obj, _TOLERANCE_KEYS, "tolerance_policy")
    if "mode" not in obj:
        raise ContractError("tolerance_policy missing required field 'mode'.")
    return TolerancePolicy(
        mode=ComparisonMode(obj["mode"]),
        atol=obj.get("atol", 0.0),
        rtol=obj.get("rtol", 0.0),
        alignment_atol=obj.get("alignment_atol", 0.0),
        zero_reference_policy=ZeroReferencePolicy(
            obj.get("zero_reference_policy", ZeroReferencePolicy.SEPARATE.value)
        ),
        reference_scale=obj.get("reference_scale"),
    )


def _parse_comparison_policy(raw: Any) -> ComparisonPolicy:
    obj = _require_mapping(raw, "comparison_policy")
    _reject_unknown_keys(obj, _COMPARISON_KEYS, "comparison_policy")
    for key in _COMPARISON_KEYS:
        if key in obj and not isinstance(obj[key], bool):
            raise ContractError(f"comparison_policy.{key} must be a boolean.")
    return ComparisonPolicy(
        allow_unit_conversion=obj.get("allow_unit_conversion", False),
        require_same_frame=obj.get("require_same_frame", True),
        allow_duplicate_coordinates=obj.get("allow_duplicate_coordinates", False),
        require_sorted_coordinates=obj.get("require_sorted_coordinates", False),
    )


def parse_verification_case(data: Any) -> VerificationCase:
    """Parse and strictly validate a JSON-decoded dictionary into a VerificationCase."""
    obj = _require_mapping(data, "root")
    _reject_unknown_keys(obj, _TOP_LEVEL_KEYS, "root")

    schema_version = obj.get("schema_version")
    if schema_version != CASE_SCHEMA_VERSION:
        raise ContractError(
            f"Unsupported case schema_version: {schema_version!r} "
            f"(expected {CASE_SCHEMA_VERSION!r}).",
            details={"schema_version": schema_version},
        )

    for req in ("case_id", "case_name", "category", "candidate", "tolerance_policy"):
        if req not in obj:
            raise ContractError(f"Verification case missing required field '{req}'.")

    try:
        category = VerificationCategory(obj["category"])
    except ValueError as exc:
        raise ContractError(f"Unknown verification category: {obj['category']!r}.") from exc

    candidate = _parse_dataset(obj["candidate"], "candidate")
    analytical_ref = (
        _parse_analytical_ref(obj["analytical_reference"])
        if obj.get("analytical_reference") is not None
        else None
    )
    ref_dataset = (
        _parse_dataset(obj["reference_dataset"], "reference_dataset")
        if obj.get("reference_dataset") is not None
        else None
    )
    tolerance_policy = _parse_tolerance_policy(obj["tolerance_policy"])
    comparison_policy = (
        _parse_comparison_policy(obj["comparison_policy"])
        if obj.get("comparison_policy") is not None
        else ComparisonPolicy()
    )

    req_ev = obj.get("required_evidence")
    if req_ev is not None:
        if not isinstance(req_ev, list) or not all(isinstance(x, str) for x in req_ev):
            raise ContractError("required_evidence must be a list of strings.")
        required_evidence = tuple(req_ev)
    else:
        required_evidence = ("candidate_digest", "reference_spec", "metrics", "classification")

    return VerificationCase(
        case_id=obj["case_id"],
        case_name=obj["case_name"],
        category=category,
        candidate=candidate,
        analytical_reference=analytical_ref,
        reference_dataset=ref_dataset,
        comparison_policy=comparison_policy,
        tolerance_policy=tolerance_policy,
        required_evidence=required_evidence,
        description=obj.get("description"),
    )


def load_verification_case(path: Path, *, base_dir: Path | None = None) -> VerificationCase:
    """Safely read and parse a verification case JSON file."""
    data = safe_read_json_file(path, base_dir=base_dir)
    return parse_verification_case(data)


def get_case_json_schema() -> dict[str, Any]:
    """Return a descriptive JSON Schema dictionary for EVVE verification cases."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "EVVE VerificationCase",
        "schema_version": CASE_SCHEMA_VERSION,
        "type": "object",
        "required": [
            "schema_version",
            "case_id",
            "case_name",
            "category",
            "candidate",
            "tolerance_policy",
        ],
        "additionalProperties": False,
        "properties": {
            "schema_version": {"type": "string", "const": CASE_SCHEMA_VERSION},
            "case_id": {"type": "string", "minLength": 1},
            "case_name": {"type": "string", "minLength": 1},
            "category": {
                "type": "string",
                "enum": [c.value for c in VerificationCategory],
            },
            "description": {"type": ["string", "null"]},
            "candidate": {"type": "object"},
            "analytical_reference": {"type": ["object", "null"]},
            "reference_dataset": {"type": ["object", "null"]},
            "tolerance_policy": {
                "type": "object",
                "required": ["mode"],
                "properties": {
                    "mode": {"type": "string", "enum": [m.value for m in ComparisonMode]},
                    "atol": {"type": "number", "minimum": 0},
                    "rtol": {"type": "number", "minimum": 0},
                    "alignment_atol": {"type": "number", "minimum": 0},
                    "zero_reference_policy": {
                        "type": "string",
                        "enum": [z.value for z in ZeroReferencePolicy],
                    },
                    "reference_scale": {"type": ["number", "null"], "exclusiveMinimum": 0},
                },
            },
            "comparison_policy": {"type": "object"},
            "required_evidence": {"type": "array", "items": {"type": "string"}},
            "extensions": {"type": "object"},
        },
    }
