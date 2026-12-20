"""Human-readable text reporting for EVVE verification results."""

from __future__ import annotations

from evve.contracts.results import VerificationResult


def format_text_report(result: VerificationResult) -> str:
    """Format a VerificationResult as a concise human-readable report."""
    lines = [
        f"Case ID:           {result.case_id}",
        f"Case Name:         {result.case_name}",
        f"Category:          {result.category.value}",
        f"Reference:         {result.reference_id}",
        f"Sample Count:      {result.sample_count}",
        (
            f"Comparison Policy: mode={result.tolerance_policy.mode.value}, "
            f"atol={result.tolerance_policy.atol}, rtol={result.tolerance_policy.rtol}, "
            f"unit_conv={result.comparison_policy.allow_unit_conversion}"
        ),
    ]
    if result.metrics is not None:
        lines.extend(
            [
                f"Maximum Error:     {result.metrics.max_abs_error:.6g}",
                f"RMSE:              {result.metrics.rmse:.6g}",
                f"Mean Abs Error:    {result.metrics.mean_abs_error:.6g}",
                (
                    f"L1 / L2 / Linf:    {result.metrics.l1_norm:.6g} / "
                    f"{result.metrics.l2_norm:.6g} / {result.metrics.linf_norm:.6g}"
                ),
            ]
        )
    else:
        lines.extend(
            [
                "Maximum Error:     N/A",
                "RMSE:              N/A",
            ]
        )

    lines.append(f"Classification:    {result.classification.value}")
    if result.error_code:
        lines.append(f"Error:             [{result.error_code}] {result.error_message}")
    if result.warnings:
        lines.append("Warnings:")
        for w in result.warnings:
            lines.append(f"  - {w}")
    else:
        lines.append("Warnings:          None")
    lines.append(f"Evidence ID:       {result.evidence_id or 'N/A'}")
    lines.append(f"Evidence Digest:   {result.evidence_digest or 'N/A'}")
    return "\n".join(lines)
