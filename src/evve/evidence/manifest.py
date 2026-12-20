"""Evidence record construction and integrity verification."""

from __future__ import annotations

import hmac
import platform
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from evve.contracts.cases import VerificationCase
from evve.contracts.evidence import (
    ALGORITHM_VERSION,
    EVIDENCE_SCHEMA_VERSION,
    EvidenceRecord,
)
from evve.contracts.results import ErrorMetrics, ResultClassification
from evve.evidence.hashing import sha256_canonical
from evve.exceptions import EvidenceIntegrityError


def build_evidence_record(
    *,
    evve_version: str,
    case: VerificationCase,
    candidate_digest: str,
    reference_id: str,
    reference_digest: str,
    metrics: ErrorMetrics | None,
    classification: ResultClassification,
    scientific_assumptions: tuple[str, ...],
    include_environment: bool = True,
    include_timestamp: bool = True,
) -> EvidenceRecord:
    """Build a signed-by-digest EvidenceRecord for a verification execution."""
    tolerance_dict: dict[str, Any] = {
        "mode": case.tolerance_policy.mode.value,
        "atol": case.tolerance_policy.atol,
        "rtol": case.tolerance_policy.rtol,
        "alignment_atol": case.tolerance_policy.alignment_atol,
        "zero_reference_policy": case.tolerance_policy.zero_reference_policy.value,
        "reference_scale": case.tolerance_policy.reference_scale,
    }
    comparison_dict: dict[str, Any] = {
        "allow_unit_conversion": case.comparison_policy.allow_unit_conversion,
        "require_same_frame": case.comparison_policy.require_same_frame,
        "allow_duplicate_coordinates": case.comparison_policy.allow_duplicate_coordinates,
        "require_sorted_coordinates": case.comparison_policy.require_sorted_coordinates,
    }

    draft = EvidenceRecord(
        schema_version=EVIDENCE_SCHEMA_VERSION,
        evve_version=evve_version,
        algorithm_version=ALGORITHM_VERSION,
        case_id=case.case_id,
        case_name=case.case_name,
        category=case.category.value,
        candidate_digest=candidate_digest,
        reference_id=reference_id,
        reference_digest=reference_digest,
        tolerance_policy=tolerance_dict,
        comparison_method=comparison_dict,
        metrics=metrics.to_dict() if metrics is not None else None,
        classification=classification.value,
        scientific_assumptions=scientific_assumptions,
    )
    digest = sha256_canonical(draft.canonical_payload())
    env = (
        {"python_version": platform.python_version(), "platform": platform.system()}
        if include_environment
        else None
    )
    ts = datetime.now(UTC).isoformat() if include_timestamp else None

    return EvidenceRecord(
        schema_version=draft.schema_version,
        evve_version=draft.evve_version,
        algorithm_version=draft.algorithm_version,
        case_id=draft.case_id,
        case_name=draft.case_name,
        category=draft.category,
        candidate_digest=draft.candidate_digest,
        reference_id=draft.reference_id,
        reference_digest=draft.reference_digest,
        tolerance_policy=draft.tolerance_policy,
        comparison_method=draft.comparison_method,
        metrics=draft.metrics,
        classification=draft.classification,
        scientific_assumptions=draft.scientific_assumptions,
        execution_status_note=draft.execution_status_note,
        canonical_digest=digest,
        environment=env,
        timestamp_utc=ts,
    )


def verify_evidence_dict(data: Mapping[str, Any]) -> EvidenceRecord:
    """Validate an evidence dictionary and verify its canonical SHA-256 digest."""
    if not isinstance(data, Mapping):
        raise EvidenceIntegrityError("Evidence payload must be a JSON object.")

    schema_version = data.get("schema_version")
    if schema_version != EVIDENCE_SCHEMA_VERSION:
        raise EvidenceIntegrityError(
            f"Unsupported evidence schema_version: {schema_version!r}.",
            details={"schema_version": schema_version},
        )

    required_fields = (
        "schema_version",
        "evve_version",
        "algorithm_version",
        "case_id",
        "case_name",
        "category",
        "candidate_digest",
        "reference_id",
        "reference_digest",
        "tolerance_policy",
        "comparison_method",
        "metrics",
        "classification",
        "scientific_assumptions",
        "execution_status_note",
        "canonical_digest",
    )
    missing = [f for f in required_fields if f not in data]
    if missing:
        raise EvidenceIntegrityError(
            f"Evidence record missing required fields: {missing}.",
            details={"missing_fields": missing},
        )

    stored_digest = data.get("canonical_digest")
    if not isinstance(stored_digest, str) or len(stored_digest) != 64:
        raise EvidenceIntegrityError("Evidence canonical_digest is missing or malformed.")

    assumptions_raw = data["scientific_assumptions"]
    if not isinstance(assumptions_raw, list) or not all(
        isinstance(a, str) for a in assumptions_raw
    ):
        raise EvidenceIntegrityError("scientific_assumptions must be a list of strings.")

    record = EvidenceRecord(
        schema_version=str(data["schema_version"]),
        evve_version=str(data["evve_version"]),
        algorithm_version=str(data["algorithm_version"]),
        case_id=str(data["case_id"]),
        case_name=str(data["case_name"]),
        category=str(data["category"]),
        candidate_digest=str(data["candidate_digest"]),
        reference_id=str(data["reference_id"]),
        reference_digest=str(data["reference_digest"]),
        tolerance_policy=dict(data["tolerance_policy"]),
        comparison_method=dict(data["comparison_method"]),
        metrics=dict(data["metrics"]) if data["metrics"] is not None else None,
        classification=str(data["classification"]),
        scientific_assumptions=tuple(assumptions_raw),
        execution_status_note=str(data["execution_status_note"]),
        canonical_digest=stored_digest,
        environment=dict(data["environment"])
        if isinstance(data.get("environment"), Mapping)
        else None,
        timestamp_utc=str(data["timestamp_utc"]) if data.get("timestamp_utc") is not None else None,
    )

    recomputed = sha256_canonical(record.canonical_payload())
    if not hmac.compare_digest(recomputed, stored_digest):
        raise EvidenceIntegrityError(
            "Evidence integrity check failed: canonical_digest mismatch.",
            details={"expected_digest": recomputed, "stored_digest": stored_digest},
        )
    return record
