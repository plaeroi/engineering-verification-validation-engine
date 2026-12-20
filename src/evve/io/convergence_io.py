"""Strict versioned JSON input parsers for EVVE v0.2.0 convergence and grid studies."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from evve.contracts.convergence import (
    ConvergencePolicy,
    ResidualHistory,
    ResidualNormalization,
    ResidualSeries,
)
from evve.contracts.grid import (
    MeshResolution,
    QuantityOfInterest,
    RefinementLevel,
    RefinementStudy,
)
from evve.exceptions import ContractError
from evve.io.safety import safe_read_json_file

CONVERGENCE_SCHEMA_VERSION: str = "2.0"

_CONV_ROOT_KEYS = frozenset({"schema_version", "history", "policy", "extensions"})
_HISTORY_KEYS = frozenset(
    {
        "history_id",
        "iterations",
        "series",
        "normalization",
        "normalization_scale",
        "qoi_history",
        "solver_stopping_criteria",
        "provenance",
    }
)
_SERIES_KEYS = frozenset(
    {"series_id", "values", "residual_definition", "unit", "signed", "required"}
)
_POLICY_KEYS = frozenset(
    {
        "absolute_threshold",
        "relative_reduction_threshold",
        "max_iterations",
        "normalization",
        "normalization_scale",
        "window_size",
        "stagnation_slope_tol",
        "divergence_slope_tol",
        "oscillation_sign_changes_min",
        "qoi_stability_tol",
        "require_stable_convergence",
    }
)

_GRID_ROOT_KEYS = frozenset(
    {
        "schema_version",
        "study_id",
        "levels",
        "refinement_ratio_tol",
        "safety_factor",
        "assumed_order",
        "allow_unequal_ratios",
        "provenance",
        "extensions",
    }
)
_LEVEL_KEYS = frozenset({"level_id", "mesh", "qoi", "iterative_error_estimate", "provenance"})
_MESH_KEYS = frozenset(
    {
        "mesh_id",
        "dimension",
        "spacing",
        "cell_count",
        "domain_measure",
        "refinement_method",
        "discretization_scheme",
        "solver_config_id",
    }
)
_QOI_KEYS = frozenset(
    {
        "name",
        "value",
        "unit",
        "definition",
        "sampling_method",
        "location",
        "solver_config_id",
        "mesh_id",
        "uncertainty_metadata",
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
    if sv != CONVERGENCE_SCHEMA_VERSION:
        raise ContractError(
            (
                f"Unsupported {context} schema_version: {sv!r} "
                f"(expected {CONVERGENCE_SCHEMA_VERSION!r})."
            ),
            details={"schema_version": sv},
        )


def parse_convergence_input(data: Any) -> tuple[ResidualHistory, ConvergencePolicy]:
    """Parse and strictly validate a residual convergence JSON payload."""
    root = _check_keys(data, _CONV_ROOT_KEYS, "convergence_root")
    _check_schema(root, "convergence")
    if "history" not in root:
        raise ContractError("Convergence input missing required field 'history'.")

    h_obj = _check_keys(root["history"], _HISTORY_KEYS, "history")
    for req in ("history_id", "iterations", "series"):
        if req not in h_obj:
            raise ContractError(f"history missing required field '{req}'.")

    raw_series = h_obj["series"]
    if not isinstance(raw_series, list) or len(raw_series) == 0:
        raise ContractError("history.series must be a non-empty list.")

    series_objs: list[ResidualSeries] = []
    for idx, item in enumerate(raw_series):
        s_obj = _check_keys(item, _SERIES_KEYS, f"history.series[{idx}]")
        for req in ("series_id", "values", "residual_definition"):
            if req not in s_obj:
                raise ContractError(f"history.series[{idx}] missing required field '{req}'.")
        series_objs.append(
            ResidualSeries(
                series_id=s_obj["series_id"],
                values=s_obj["values"],
                residual_definition=s_obj["residual_definition"],
                unit=s_obj.get("unit", "1"),
                signed=bool(s_obj.get("signed", False)),
                required=bool(s_obj.get("required", True)),
            )
        )

    history = ResidualHistory(
        history_id=h_obj["history_id"],
        iterations=h_obj["iterations"],
        series=tuple(series_objs),
        normalization=ResidualNormalization(h_obj.get("normalization", "none")),
        normalization_scale=h_obj.get("normalization_scale"),
        qoi_history=h_obj.get("qoi_history"),
        solver_stopping_criteria=h_obj.get("solver_stopping_criteria", {}),
        provenance=h_obj.get("provenance"),
    )

    p_raw = root.get("policy", {})
    p_obj = _check_keys(p_raw, _POLICY_KEYS, "policy")
    policy = ConvergencePolicy(
        absolute_threshold=p_obj.get("absolute_threshold"),
        relative_reduction_threshold=p_obj.get("relative_reduction_threshold"),
        max_iterations=p_obj.get("max_iterations"),
        normalization=ResidualNormalization(p_obj.get("normalization", "none")),
        normalization_scale=p_obj.get("normalization_scale"),
        window_size=p_obj.get("window_size", 5),
        stagnation_slope_tol=p_obj.get("stagnation_slope_tol", 1e-3),
        divergence_slope_tol=p_obj.get("divergence_slope_tol", 1e-2),
        oscillation_sign_changes_min=p_obj.get("oscillation_sign_changes_min", 3),
        qoi_stability_tol=p_obj.get("qoi_stability_tol"),
        require_stable_convergence=bool(p_obj.get("require_stable_convergence", False)),
    )
    return history, policy


def load_convergence_input(
    path: Path, *, base_dir: Path | None = None
) -> tuple[ResidualHistory, ConvergencePolicy]:
    """Safely read and parse a residual convergence JSON file."""
    return parse_convergence_input(safe_read_json_file(path, base_dir=base_dir))


def parse_refinement_study(data: Any) -> RefinementStudy:
    """Parse and strictly validate a grid refinement study JSON payload."""
    root = _check_keys(data, _GRID_ROOT_KEYS, "refinement_study")
    _check_schema(root, "refinement_study")
    for req in ("study_id", "levels"):
        if req not in root:
            raise ContractError(f"refinement_study missing required field '{req}'.")

    raw_levels = root["levels"]
    if not isinstance(raw_levels, list) or len(raw_levels) == 0:
        raise ContractError("refinement_study.levels must be a non-empty list.")

    levels: list[RefinementLevel] = []
    for idx, item in enumerate(raw_levels):
        l_obj = _check_keys(item, _LEVEL_KEYS, f"levels[{idx}]")
        for req in ("level_id", "mesh", "qoi"):
            if req not in l_obj:
                raise ContractError(f"levels[{idx}] missing required field '{req}'.")

        m_obj = _check_keys(l_obj["mesh"], _MESH_KEYS, f"levels[{idx}].mesh")
        for req in ("mesh_id", "dimension"):
            if req not in m_obj:
                raise ContractError(f"levels[{idx}].mesh missing required field '{req}'.")
        mesh = MeshResolution(
            mesh_id=m_obj["mesh_id"],
            dimension=m_obj["dimension"],
            spacing=m_obj.get("spacing"),
            cell_count=m_obj.get("cell_count"),
            domain_measure=m_obj.get("domain_measure"),
            refinement_method=m_obj.get("refinement_method"),
            discretization_scheme=m_obj.get("discretization_scheme"),
            solver_config_id=m_obj.get("solver_config_id"),
        )

        q_obj = _check_keys(l_obj["qoi"], _QOI_KEYS, f"levels[{idx}].qoi")
        for req in ("name", "value", "unit", "definition"):
            if req not in q_obj:
                raise ContractError(f"levels[{idx}].qoi missing required field '{req}'.")
        qoi = QuantityOfInterest(
            name=q_obj["name"],
            value=q_obj["value"],
            unit=q_obj["unit"],
            definition=q_obj["definition"],
            sampling_method=q_obj.get("sampling_method", "pointwise"),
            location=q_obj.get("location"),
            solver_config_id=q_obj.get("solver_config_id"),
            mesh_id=q_obj.get("mesh_id"),
            uncertainty_metadata=q_obj.get("uncertainty_metadata", {}),
        )

        levels.append(
            RefinementLevel(
                level_id=l_obj["level_id"],
                mesh=mesh,
                qoi=qoi,
                iterative_error_estimate=l_obj.get("iterative_error_estimate"),
                provenance=l_obj.get("provenance"),
            )
        )

    return RefinementStudy(
        study_id=root["study_id"],
        levels=tuple(levels),
        refinement_ratio_tol=root.get("refinement_ratio_tol", 1e-6),
        safety_factor=root.get("safety_factor"),
        assumed_order=root.get("assumed_order"),
        allow_unequal_ratios=bool(root.get("allow_unequal_ratios", False)),
        provenance=root.get("provenance"),
    )


def load_refinement_study(path: Path, *, base_dir: Path | None = None) -> RefinementStudy:
    """Safely read and parse a grid refinement study JSON file."""
    return parse_refinement_study(safe_read_json_file(path, base_dir=base_dir))
