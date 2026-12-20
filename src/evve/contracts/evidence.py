"""Evidence and provenance contracts for EVVE."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

EVIDENCE_SCHEMA_VERSION: str = "1.0"
EVIDENCE_SCHEMA_VERSION_V2: str = "2.0"
EVIDENCE_SCHEMA_VERSION_V3: str = "3.0"
EVIDENCE_SCHEMA_VERSION_V4: str = "4.0"
EVIDENCE_SCHEMA_VERSION_V5: str = "5.0"
EVIDENCE_SCHEMA_VERSION_V6: str = "6.0"
ALGORITHM_VERSION: str = "0.6.0"


@dataclass(frozen=True, slots=True)
class EvidenceRecord:
    """Typed verification evidence record.

    Separates canonical scientific payload fields (used for SHA-256 integrity
    digesting) from optional operational metadata (`timestamp_utc`, `environment`).
    """

    schema_version: str
    evve_version: str
    algorithm_version: str
    case_id: str
    case_name: str
    category: str
    candidate_digest: str
    reference_id: str
    reference_digest: str
    tolerance_policy: dict[str, Any]
    comparison_method: dict[str, Any]
    metrics: dict[str, Any] | None
    classification: str
    scientific_assumptions: tuple[str, ...] = ()
    execution_status_note: str = (
        "Execution evidence only; does not establish physical validity or certification."
    )
    canonical_digest: str | None = None
    environment: dict[str, Any] | None = field(default=None)
    timestamp_utc: str | None = field(default=None)

    def canonical_payload(self) -> dict[str, Any]:
        """Return the deterministic scientific payload excluding volatile metadata."""
        return {
            "schema_version": self.schema_version,
            "evve_version": self.evve_version,
            "algorithm_version": self.algorithm_version,
            "case_id": self.case_id,
            "case_name": self.case_name,
            "category": self.category,
            "candidate_digest": self.candidate_digest,
            "reference_id": self.reference_id,
            "reference_digest": self.reference_digest,
            "tolerance_policy": self.tolerance_policy,
            "comparison_method": self.comparison_method,
            "metrics": self.metrics,
            "classification": self.classification,
            "scientific_assumptions": list(self.scientific_assumptions),
            "execution_status_note": self.execution_status_note,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete evidence record including digest and optional metadata."""
        payload = self.canonical_payload()
        payload["canonical_digest"] = self.canonical_digest
        if self.environment is not None:
            payload["environment"] = self.environment
        if self.timestamp_utc is not None:
            payload["timestamp_utc"] = self.timestamp_utc
        return payload
