"""JSON and text reporting for EVVE v0.4.0 uncertainty and experimental validation."""

from __future__ import annotations

import json
from typing import Any

from evve.contracts.evidence import EVIDENCE_SCHEMA_VERSION_V4
from evve.contracts.validation import (
    TypeAUncertaintyResult,
    UncertaintyBudget,
    UncertaintyPropagationResult,
    ValidationResult,
)
from evve.core.engine import EVVE_VERSION


def validation_result_to_dict(result: ValidationResult) -> dict[str, Any]:
    """Convert ValidationResult to a deterministic JSON-serializable dictionary."""
    return {
        "schema_version": EVIDENCE_SCHEMA_VERSION_V4,
        "evve_version": EVVE_VERSION,
        "case_id": result.case_id,
        "case_name": result.case_name,
        "quantity_name": result.quantity_name,
        "unit": result.unit,
        "classification": result.classification.value,
        "summary": result.summary.to_dict() if result.summary else None,
        "pointwise": [m.to_dict() for m in result.pointwise],
        "assumptions": [a.to_dict() for a in result.assumptions],
        "warnings": [w.to_dict() for w in result.warnings],
        "error_code": result.error_code,
        "error_message": result.error_message,
        "evidence_digest": result.evidence_digest,
    }


def format_validation_json(result: ValidationResult) -> str:
    """Format ValidationResult as deterministic JSON."""
    return json.dumps(
        validation_result_to_dict(result),
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )


def format_validation_text(result: ValidationResult) -> str:
    """Format ValidationResult as human-readable text."""
    lines = [
        f"Case ID:          {result.case_id}",
        f"Measured Qty:     {result.quantity_name} ({result.unit})",
    ]
    if result.summary is not None:
        s = result.summary
        max_z = (
            f"{s.max_abs_standardized_discrepancy:.4g}"
            if s.max_abs_standardized_discrepancy is not None
            else "N/A"
        )
        lines.extend(
            [
                f"Pairs Compared:   {s.pair_count}",
                f"Mean Discrepancy: {s.mean_signed_discrepancy:.6g} {s.unit}",
                f"RMS Discrepancy:  {s.rms_discrepancy:.6g} {s.unit}",
                f"Max |Discrep.|:   {s.max_abs_discrepancy:.6g} {s.unit}",
                f"Max |z|:          {max_z}",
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


def format_type_a_text(res: TypeAUncertaintyResult) -> str:
    """Format TypeAUncertaintyResult as human-readable text."""
    return "\n".join(
        [
            f"Sample Count:     {res.sample_count} (dof={res.degrees_of_freedom})",
            f"Mean:             {res.mean:.6g} {res.unit}",
            f"Sample Std Dev:   {res.sample_std:.6g} {res.unit}",
            f"Std Unc. (Mean):  {res.standard_uncertainty_mean:.6g} {res.unit}",
        ]
    )


def format_budget_text(budget: UncertaintyBudget) -> str:
    """Format UncertaintyBudget as human-readable text."""
    lines = [
        f"Quantity:         {budget.quantity_name} ({budget.unit})",
        f"Combined Std Unc: {budget.combined_standard_uncertainty:.6g} {budget.unit}",
    ]
    if budget.expanded_uncertainty is not None:
        lines.append(
            f"Expanded (k={budget.coverage_factor}): "
            f"{budget.expanded_uncertainty:.6g} {budget.unit}"
        )
    lines.append("Components:")
    for e in budget.entries:
        lines.append(
            f"  - {e.component_id} ({e.evaluation_type}/{e.distribution}): "
            f"u={e.standard_uncertainty:.4g}, c={e.sensitivity:.4g}, "
            f"var={e.variance_contribution:.4g}"
        )
    return "\n".join(lines)


def format_propagation_text(res: UncertaintyPropagationResult) -> str:
    """Format UncertaintyPropagationResult as human-readable text."""
    lines = [
        f"Model:            {res.model_id}",
        f"Output Value:     {res.output_value:.6g} {res.output_unit}",
        f"Combined Std Unc: {res.combined_standard_uncertainty:.6g} {res.output_unit}",
    ]
    if res.expanded_uncertainty is not None:
        lines.append(
            f"Expanded (k={res.coverage_factor}): {res.expanded_uncertainty:.6g} {res.output_unit}"
        )
    return "\n".join(lines)
