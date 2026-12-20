"""JSON and text reporting for EVVE v0.3.0 conservation auditing."""

from __future__ import annotations

import json
from typing import Any

from evve.contracts.conservation import ConservationResult
from evve.contracts.evidence import EVIDENCE_SCHEMA_VERSION_V3
from evve.core.engine import EVVE_VERSION


def conservation_result_to_dict(result: ConservationResult) -> dict[str, Any]:
    """Convert ConservationResult to a deterministic JSON-serializable dictionary."""
    return {
        "schema_version": EVIDENCE_SCHEMA_VERSION_V3,
        "evve_version": EVVE_VERSION,
        "case_id": result.case_id,
        "case_name": result.case_name,
        "conserved_quantity": result.conserved_quantity,
        "cv_id": result.cv_id,
        "steady_state": result.steady_state,
        "rate_unit": result.rate_unit,
        "classification": result.classification.value,
        "diagnostic": result.diagnostic.to_dict() if result.diagnostic else None,
        "consistency": result.consistency.to_dict() if result.consistency else None,
        "assumptions": [a.to_dict() for a in result.assumptions],
        "warnings": [w.to_dict() for w in result.warnings],
        "error_code": result.error_code,
        "error_message": result.error_message,
        "evidence_digest": result.evidence_digest,
    }


def format_conservation_json(result: ConservationResult) -> str:
    """Format ConservationResult as deterministic JSON."""
    return json.dumps(
        conservation_result_to_dict(result),
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )


def format_conservation_text(result: ConservationResult) -> str:
    """Format ConservationResult as human-readable text."""
    lines = [
        f"Case ID:             {result.case_id}",
        (
            f"Conserved Quantity:  {result.conserved_quantity} "
            f"({'steady' if result.steady_state else 'transient'})"
        ),
        f"Control Volume:      {result.cv_id}",
        f"Units:               {result.rate_unit}",
    ]
    if result.diagnostic is not None:
        d = result.diagnostic
        norm_str = f"{d.normalized_imbalance:.6g}" if d.normalized_imbalance is not None else "N/A"
        lines.extend(
            [
                f"Storage Rate:        {d.storage_rate:.6g} {result.rate_unit}",
                f"Net Boundary Flux:   {d.net_boundary_flux:.6g} {result.rate_unit} "
                f"(out={d.total_outward_flux:.6g}, in={d.total_inward_flux:.6g})",
                f"Net Source Rate:     {d.net_source_rate:.6g} {result.rate_unit}",
                f"Absolute Residual:   {d.conservation_residual:.6g} {result.rate_unit} "
                f"(|R|={d.absolute_imbalance:.6g})",
                f"Normalized Imbal.:   {norm_str}",
            ]
        )
    lines.append(f"Classification:      {result.classification.value}")
    if result.error_code:
        lines.append(f"Error:               [{result.error_code}] {result.error_message}")
    if result.warnings:
        lines.append("Warnings:")
        for w in result.warnings:
            lines.append(f"  - [{w.code}] {w.message}")
    lines.append(f"Evidence Digest:     {result.evidence_digest or 'N/A'}")
    return "\n".join(lines)
