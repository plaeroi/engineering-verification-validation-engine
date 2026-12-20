"""JSON and text reporting for EVVE v0.5.0 Monte Carlo and time-series analysis."""

from __future__ import annotations

import json
from typing import Any

from evve.contracts.evidence import EVIDENCE_SCHEMA_VERSION_V5, EVIDENCE_SCHEMA_VERSION_V6
from evve.contracts.monte_carlo import MethodComparisonResult, MonteCarloResult
from evve.contracts.time_series import TimeSeriesUncertaintyResult
from evve.core.engine import EVVE_VERSION


def monte_carlo_result_to_dict(result: MonteCarloResult) -> dict[str, Any]:
    """Convert MonteCarloResult to deterministic JSON-serializable dictionary."""
    return {
        "schema_version": EVIDENCE_SCHEMA_VERSION_V6,
        "evve_version": EVVE_VERSION,
        "run_id": result.run_id,
        "model_id": result.model_id,
        "output_unit": result.output_unit,
        "seed": result.seed,
        "classification": result.classification.value,
        "summary": result.summary.to_dict() if result.summary else None,
        "diagnostics": result.diagnostics.to_dict() if result.diagnostics else None,
        "assumptions": [a.to_dict() for a in result.assumptions],
        "warnings": [w.to_dict() for w in result.warnings],
        "error_code": result.error_code,
        "error_message": result.error_message,
        "evidence_digest": result.evidence_digest,
    }


def format_monte_carlo_json(result: MonteCarloResult) -> str:
    """Format MonteCarloResult as deterministic JSON."""
    return json.dumps(
        monte_carlo_result_to_dict(result),
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )


def format_monte_carlo_text(result: MonteCarloResult) -> str:
    """Format MonteCarloResult as human-readable text."""
    lines = [
        f"Run ID:           {result.run_id}",
        f"Model:            {result.model_id}",
        f"Seed:             {result.seed}",
        f"Output Unit:      {result.output_unit}",
    ]
    if result.summary is not None:
        s = result.summary
        mcse_str = (
            f"{s.mcse:.6g} {result.output_unit}"
            if s.mcse is not None
            else "N/A (deterministic QMC)"
        )
        lines.extend(
            [
                f"Samples (valid):  {s.valid_count} / {s.sample_count} (invalid={s.invalid_count})",
                f"Mean:             {s.mean:.6g} {result.output_unit}",
                f"Std Dev:          {s.std:.6g} {result.output_unit}",
                f"MCSE (mean):      {mcse_str}",
                f"Range:            [{s.minimum:.6g}, {s.maximum:.6g}]",
            ]
        )
    lines.append(f"Classification:   {result.classification.value}")
    if result.error_code:
        lines.append(f"Error:            [{result.error_code}] {result.error_message}")
    if result.warnings:
        lines.append("Warnings:")
        for w in result.warnings:
            lines.append(f"  - [{w.code}] {w.message}")
    lines.append(f"Evidence Digest:  {result.evidence_digest or 'N/A'}")
    return "\n".join(lines)


def method_comparison_to_dict(res: MethodComparisonResult) -> dict[str, Any]:
    """Convert MethodComparisonResult to deterministic dictionary."""
    return {
        "schema_version": EVIDENCE_SCHEMA_VERSION_V5,
        "evve_version": EVVE_VERSION,
        "model_id": res.model_id,
        "output_unit": res.output_unit,
        "first_order_value": res.first_order_value,
        "first_order_uncertainty": res.first_order_uncertainty,
        "mc_mean": res.mc_mean,
        "mc_std": res.mc_std,
        "mc_se": res.mc_se,
        "relative_std_diff": res.relative_std_diff,
        "mean_shift": res.mean_shift,
        "nonlinearity_warnings": [w.to_dict() for w in res.nonlinearity_warnings],
        "classification": res.classification.value,
        "evidence_digest": res.evidence_digest,
    }


def time_series_result_to_dict(result: TimeSeriesUncertaintyResult) -> dict[str, Any]:
    """Convert TimeSeriesUncertaintyResult to deterministic dictionary."""
    return {
        "schema_version": EVIDENCE_SCHEMA_VERSION_V5,
        "evve_version": EVVE_VERSION,
        "series_id": result.series_id,
        "unit": result.unit,
        "sample_count": result.sample_count,
        "mean": result.mean,
        "sample_std": result.sample_std,
        "standard_uncertainty_mean": result.standard_uncertainty_mean,
        "classification": result.classification.value,
        "autocorrelation": result.autocorrelation.to_dict() if result.autocorrelation else None,
        "effective_sample_size": (
            result.effective_sample_size.to_dict() if result.effective_sample_size else None
        ),
        "stationarity": result.stationarity.to_dict() if result.stationarity else None,
        "assumptions": [a.to_dict() for a in result.assumptions],
        "warnings": [w.to_dict() for w in result.warnings],
        "error_code": result.error_code,
        "error_message": result.error_message,
        "evidence_digest": result.evidence_digest,
    }


def format_time_series_json(result: TimeSeriesUncertaintyResult) -> str:
    """Format TimeSeriesUncertaintyResult as deterministic JSON."""
    return json.dumps(
        time_series_result_to_dict(result),
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )


def format_time_series_text(result: TimeSeriesUncertaintyResult) -> str:
    """Format TimeSeriesUncertaintyResult as human-readable text."""
    lines = [
        f"Series ID:        {result.series_id}",
        f"Sample Count:     {result.sample_count}",
        f"Mean:             {result.mean:.6g} {result.unit}",
        f"Sample Std Dev:   {result.sample_std:.6g} {result.unit}",
    ]
    if result.effective_sample_size is not None:
        ess = result.effective_sample_size
        lines.append(
            f"Effective n_eff:  {ess.effective_sample_size:.4g} (trunc_lag={ess.truncation_lag})"
        )
    if result.standard_uncertainty_mean is not None:
        lines.append(f"Std Unc. (Mean):  {result.standard_uncertainty_mean:.6g} {result.unit}")
    lines.append(f"Classification:   {result.classification.value}")
    if result.error_code:
        lines.append(f"Error:            [{result.error_code}] {result.error_message}")
    if result.warnings:
        lines.append("Warnings:")
        for w in result.warnings:
            lines.append(f"  - [{w.code}] {w.message}")
    lines.append(f"Evidence Digest:  {result.evidence_digest or 'N/A'}")
    return "\n".join(lines)
