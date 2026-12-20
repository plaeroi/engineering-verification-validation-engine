"""Strict versioned JSON parsers for EVVE v0.5.0 Monte Carlo and time-series inputs."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from evve.contracts.monte_carlo import (
    CorrelationModel,
    MCDistributionKind,
    MCFailurePolicy,
    MonteCarloInput,
    MonteCarloPolicy,
    SamplingStrategy,
)
from evve.contracts.time_series import ESSMethod, TimeSeriesObservation, TimeSeriesUncertaintyPolicy
from evve.contracts.validation import CovarianceMatrix, MeasurementModelId
from evve.exceptions import ContractError
from evve.io.safety import safe_read_json_file

PHASE5_SCHEMA_VERSION: str = "5.0"
PHASE6_SCHEMA_VERSION: str = "6.0"
_SUPPORTED_PHASE5_6_VERSIONS = frozenset({PHASE5_SCHEMA_VERSION, PHASE6_SCHEMA_VERSION})

_MC_ROOT_KEYS = frozenset(
    {
        "schema_version",
        "run_id",
        "model_id",
        "inputs",
        "policy",
        "covariance",
        "weights",
        "output_unit",
        "extensions",
    }
)
_MC_INP_KEYS = frozenset(
    {
        "variable_id",
        "distribution",
        "unit",
        "mean",
        "std",
        "low",
        "high",
        "center",
        "half_width",
        "empirical_values",
        "empirical_probs",
    }
)
_MC_POL_KEYS = frozenset(
    {
        "seed",
        "num_samples",
        "num_batches",
        "quantiles",
        "target_abs_mcse",
        "target_rel_mcse",
        "failure_policy",
        "retain_samples",
        "sampling_strategy",
        "correlation_model",
        "num_replicates",
        "skip_halton",
    }
)
_COV_KEYS = frozenset({"variable_names", "matrix", "unit", "psd_tol"})

_TS_ROOT_KEYS = frozenset({"schema_version", "observation", "policy", "extensions"})
_TS_OBS_KEYS = frozenset(
    {"series_id", "values", "unit", "sample_interval", "timestamps", "time_unit", "provenance"}
)
_TS_POL_KEYS = frozenset(
    {
        "min_samples",
        "max_lag",
        "regularity_rel_tol",
        "mean_drift_ratio_tol",
        "variance_ratio_tol",
        "fail_on_nonstationary",
        "ess_method",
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
    if sv not in _SUPPORTED_PHASE5_6_VERSIONS:
        raise ContractError(
            f"Unsupported {context} schema_version: {sv!r} "
            f"(expected one of {sorted(_SUPPORTED_PHASE5_6_VERSIONS)}).",
            details={"schema_version": sv},
        )


def load_monte_carlo_input(path: Path) -> dict[str, Any]:
    """Safely read and strictly parse a schema 5.0 Monte Carlo JSON input."""
    root = _check_keys(safe_read_json_file(path), _MC_ROOT_KEYS, "monte_carlo_root")
    _check_schema(root, "monte_carlo")
    for req in ("run_id", "model_id", "inputs", "policy"):
        if req not in root:
            raise ContractError(f"monte_carlo input missing '{req}'.")

    raw_inputs = root["inputs"]
    if not isinstance(raw_inputs, list) or len(raw_inputs) == 0:
        raise ContractError("monte_carlo.inputs must be a non-empty list.")
    inputs: list[MonteCarloInput] = []
    for i, item in enumerate(raw_inputs):
        o = _check_keys(item, _MC_INP_KEYS, f"inputs[{i}]")
        for req in ("variable_id", "distribution"):
            if req not in o:
                raise ContractError(f"inputs[{i}] missing '{req}'.")
        inputs.append(
            MonteCarloInput(
                variable_id=o["variable_id"],
                distribution=MCDistributionKind(o["distribution"]),
                unit=o.get("unit", "1"),
                mean=o.get("mean"),
                std=o.get("std"),
                low=o.get("low"),
                high=o.get("high"),
                center=o.get("center"),
                half_width=o.get("half_width"),
                empirical_values=(
                    tuple(o["empirical_values"]) if o.get("empirical_values") is not None else None
                ),
                empirical_probs=(
                    tuple(o["empirical_probs"]) if o.get("empirical_probs") is not None else None
                ),
            )
        )

    pol_obj = _check_keys(root["policy"], _MC_POL_KEYS, "policy")
    if "seed" not in pol_obj:
        raise ContractError("monte_carlo.policy missing required field 'seed'.")
    policy = MonteCarloPolicy(
        seed=pol_obj["seed"],
        num_samples=pol_obj.get("num_samples", 10_000),
        num_batches=pol_obj.get("num_batches", 10),
        quantiles=tuple(pol_obj.get("quantiles", [0.05, 0.25, 0.5, 0.75, 0.95])),
        target_abs_mcse=pol_obj.get("target_abs_mcse"),
        target_rel_mcse=pol_obj.get("target_rel_mcse"),
        failure_policy=MCFailurePolicy(pol_obj.get("failure_policy", "reject_run")),
        retain_samples=bool(pol_obj.get("retain_samples", False)),
        sampling_strategy=SamplingStrategy(pol_obj.get("sampling_strategy", "pseudorandom")),
        correlation_model=CorrelationModel(pol_obj.get("correlation_model", "none")),
        num_replicates=pol_obj.get("num_replicates", 8),
        skip_halton=pol_obj.get("skip_halton", 1),
    )

    cov: CovarianceMatrix | None = None
    if root.get("covariance") is not None:
        c_obj = _check_keys(root["covariance"], _COV_KEYS, "covariance")
        for req in ("variable_names", "matrix"):
            if req not in c_obj:
                raise ContractError(f"covariance missing '{req}'.")
        cov = CovarianceMatrix(
            variable_names=tuple(c_obj["variable_names"]),
            matrix=tuple(tuple(r) for r in c_obj["matrix"]),
            unit=c_obj.get("unit", "1"),
            psd_tol=c_obj.get("psd_tol", 1e-12),
        )

    return {
        "run_id": root["run_id"],
        "model_id": MeasurementModelId(root["model_id"]),
        "inputs": tuple(inputs),
        "policy": policy,
        "covariance": cov,
        "weights": root.get("weights"),
        "output_unit": root.get("output_unit", "1"),
    }


def load_time_series_input(
    path: Path,
) -> tuple[TimeSeriesObservation, TimeSeriesUncertaintyPolicy]:
    """Safely read and strictly parse a schema 5.0 time-series JSON input."""
    root = _check_keys(safe_read_json_file(path), _TS_ROOT_KEYS, "timeseries_root")
    _check_schema(root, "timeseries")
    if "observation" not in root:
        raise ContractError("timeseries input missing 'observation'.")

    o = _check_keys(root["observation"], _TS_OBS_KEYS, "observation")
    for req in ("series_id", "values"):
        if req not in o:
            raise ContractError(f"observation missing '{req}'.")
    obs = TimeSeriesObservation(
        series_id=o["series_id"],
        values=tuple(o["values"]),
        unit=o.get("unit", "1"),
        sample_interval=o.get("sample_interval"),
        timestamps=tuple(o["timestamps"]) if o.get("timestamps") is not None else None,
        time_unit=o.get("time_unit", "s"),
        provenance=o.get("provenance"),
    )

    p = _check_keys(root.get("policy", {}), _TS_POL_KEYS, "policy")
    pol = TimeSeriesUncertaintyPolicy(
        min_samples=p.get("min_samples", 20),
        max_lag=p.get("max_lag"),
        regularity_rel_tol=p.get("regularity_rel_tol", 1e-6),
        mean_drift_ratio_tol=p.get("mean_drift_ratio_tol", 1.0),
        variance_ratio_tol=p.get("variance_ratio_tol", 4.0),
        fail_on_nonstationary=bool(p.get("fail_on_nonstationary", True)),
        ess_method=ESSMethod(p.get("ess_method", "initial_positive_sequence")),
    )
    return obs, pol
