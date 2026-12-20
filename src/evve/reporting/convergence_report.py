"""JSON and text reporting for EVVE v0.2.0 convergence and grid verification."""

from __future__ import annotations

import json
from typing import Any

from evve.contracts.convergence import ConvergenceResult
from evve.contracts.evidence import EVIDENCE_SCHEMA_VERSION_V2
from evve.contracts.grid import GridVerificationReport
from evve.core.engine import EVVE_VERSION


def convergence_result_to_dict(result: ConvergenceResult) -> dict[str, Any]:
    """Convert ConvergenceResult to a deterministic JSON-serializable dictionary."""
    return {
        "schema_version": EVIDENCE_SCHEMA_VERSION_V2,
        "evve_version": EVVE_VERSION,
        "history_id": result.history_id,
        "global_status": result.global_status.value,
        "verification_classification": result.verification_classification.value,
        "aggregation_rule": result.aggregation_rule,
        "diagnostics": [d.to_dict() for d in result.diagnostics],
        "assumptions": [a.to_dict() for a in result.assumptions],
        "warnings": [w.to_dict() for w in result.warnings],
        "evidence_digest": result.evidence_digest,
    }


def format_convergence_json(result: ConvergenceResult) -> str:
    """Format ConvergenceResult as deterministic JSON."""
    return json.dumps(
        convergence_result_to_dict(result),
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )


def format_convergence_text(result: ConvergenceResult) -> str:
    """Format ConvergenceResult as human-readable text."""
    lines = [
        f"History ID:        {result.history_id}",
        f"Global Status:     {result.global_status.value}",
        f"Classification:    {result.verification_classification.value}",
        f"Aggregation Rule:  {result.aggregation_rule}",
        "Residual Series:",
    ]
    for d in result.diagnostics:
        m = d.metrics
        log_red = f"{m.log10_reduction:.3f}" if m.log10_reduction is not None else "N/A"
        lines.append(
            f"  - {d.series_id}: status={d.status.value}, init={m.initial_residual:.4g}, "
            f"final={m.final_residual:.4g}, log10_red={log_red}"
        )
    if result.warnings:
        lines.append("Warnings:")
        for w in result.warnings:
            lines.append(f"  - [{w.code}] {w.message}")
    lines.append(f"Evidence Digest:   {result.evidence_digest or 'N/A'}")
    return "\n".join(lines)


def grid_report_to_dict(report: GridVerificationReport) -> dict[str, Any]:
    """Convert GridVerificationReport to a deterministic JSON-serializable dictionary."""
    return {
        "schema_version": EVIDENCE_SCHEMA_VERSION_V2,
        "evve_version": EVVE_VERSION,
        "study_id": report.study_id,
        "classification": report.classification.value,
        "level_count": report.level_count,
        "ordered_mesh_ids": list(report.ordered_mesh_ids),
        "ordered_spacings": list(report.ordered_spacings),
        "ordered_values": list(report.ordered_values),
        "unit": report.unit,
        "observed_order": report.observed_order.to_dict() if report.observed_order else None,
        "richardson": report.richardson.to_dict() if report.richardson else None,
        "gci": report.gci.to_dict() if report.gci else None,
        "assumptions": [a.to_dict() for a in report.assumptions],
        "warnings": [w.to_dict() for w in report.warnings],
        "error_code": report.error_code,
        "error_message": report.error_message,
        "evidence_digest": report.evidence_digest,
    }


def format_grid_json(report: GridVerificationReport) -> str:
    """Format GridVerificationReport as deterministic JSON."""
    return json.dumps(
        grid_report_to_dict(report),
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )


def format_grid_text(report: GridVerificationReport) -> str:
    """Format GridVerificationReport as human-readable text."""
    lines = [
        f"Study ID:          {report.study_id}",
        f"Classification:    {report.classification.value}",
        f"Level Count:       {report.level_count}",
        f"Meshes (fine->c):  {', '.join(report.ordered_mesh_ids)}",
        f"Spacings:          {', '.join(f'{h:.6g}' for h in report.ordered_spacings)}",
        f"QoI Values ({report.unit}): {', '.join(f'{v:.6g}' for v in report.ordered_values)}",
    ]
    if report.observed_order is not None:
        oo = report.observed_order
        p_str = f"{oo.observed_order:.6g}" if oo.observed_order is not None else "N/A"
        lines.append(f"Observed Order:    {p_str} (pattern={oo.pattern.value})")
    if report.richardson is not None:
        r = report.richardson
        lines.append(
            f"Richardson f_ext:  {r.extrapolated_value:.8g} {r.unit} "
            f"(order_source={r.order_source}, est_fine_err={r.estimated_fine_error:.4g})"
        )
    if report.gci is not None:
        g = report.gci
        g12 = f"{g.gci_12_relative * 100:.4g}%" if g.gci_12_relative is not None else "N/A"
        asymp = f"{g.asymptotic_range_ratio:.4g}" if g.asymptotic_range_ratio is not None else "N/A"
        lines.append(
            f"GCI_12 (Fs={g.safety_factor}): {g12} (abs={g.gci_12_absolute:.4g} {g.unit}, "
            f"asymp_ratio={asymp})"
        )
    if report.error_code:
        lines.append(f"Error:             [{report.error_code}] {report.error_message}")
    if report.warnings:
        lines.append("Warnings:")
        for w in report.warnings:
            lines.append(f"  - [{w.code}] {w.message}")
    lines.append(f"Evidence Digest:   {report.evidence_digest or 'N/A'}")
    return "\n".join(lines)
