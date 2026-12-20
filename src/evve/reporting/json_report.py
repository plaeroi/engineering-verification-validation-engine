"""Deterministic JSON reporting for EVVE verification results."""

from __future__ import annotations

import json
from typing import Any

from evve.contracts.evidence import EvidenceRecord
from evve.contracts.results import VerificationResult


def result_to_dict(
    result: VerificationResult, evidence: EvidenceRecord | None = None
) -> dict[str, Any]:
    """Convert a VerificationResult (and optional EvidenceRecord) to a JSON-serializable dict."""
    payload: dict[str, Any] = {
        "case_id": result.case_id,
        "case_name": result.case_name,
        "category": result.category.value,
        "classification": result.classification.value,
        "reference_id": result.reference_id,
        "sample_count": result.sample_count,
        "tolerance_policy": {
            "mode": result.tolerance_policy.mode.value,
            "atol": result.tolerance_policy.atol,
            "rtol": result.tolerance_policy.rtol,
            "alignment_atol": result.tolerance_policy.alignment_atol,
            "zero_reference_policy": result.tolerance_policy.zero_reference_policy.value,
            "reference_scale": result.tolerance_policy.reference_scale,
        },
        "comparison_policy": {
            "allow_unit_conversion": result.comparison_policy.allow_unit_conversion,
            "require_same_frame": result.comparison_policy.require_same_frame,
            "allow_duplicate_coordinates": result.comparison_policy.allow_duplicate_coordinates,
            "require_sorted_coordinates": result.comparison_policy.require_sorted_coordinates,
        },
        "metrics": result.metrics.to_dict() if result.metrics is not None else None,
        "passed_point_count": result.passed_point_count,
        "failed_point_count": result.failed_point_count,
        "max_normalized_residual": result.max_normalized_residual,
        "warnings": list(result.warnings),
        "error_code": result.error_code,
        "error_message": result.error_message,
        "evidence_id": result.evidence_id,
        "evidence_digest": result.evidence_digest,
    }
    if evidence is not None:
        payload["evidence"] = evidence.to_dict()
    return payload


def format_json_report(result: VerificationResult, evidence: EvidenceRecord | None = None) -> str:
    """Format a VerificationResult as deterministic indented JSON."""
    return json.dumps(
        result_to_dict(result, evidence=evidence),
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )
