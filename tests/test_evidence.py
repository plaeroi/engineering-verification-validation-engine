"""Evidence integrity, canonical hashing, and store tests (Gate H.35)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evve.contracts import (
    AnalyticalReferenceSpec,
    ComparisonMode,
    TolerancePolicy,
    VerificationCase,
    VerificationCategory,
    VerificationDataset,
)
from evve.core.engine import verify_case
from evve.evidence import EvidenceStore, canonical_dumps, sha256_canonical, verify_evidence_dict
from evve.exceptions import EvidenceIntegrityError


def _sample_case(dep: tuple[float, ...] = (1.0, 3.0, 5.0)) -> VerificationCase:
    return VerificationCase(
        case_id="ev-case-001",
        case_name="Evidence Test",
        category=VerificationCategory.ANALYTICAL_COMPARISON,
        candidate=VerificationDataset(
            dataset_id="ds-ev",
            independent=(0.0, 1.0, 2.0),
            dependent=dep,
            independent_unit="s",
            dependent_unit="m",
        ),
        analytical_reference=AnalyticalReferenceSpec(
            reference_id="linear",
            parameters={"a": 2.0, "b": 1.0},
            independent_unit="s",
            output_unit="m",
        ),
        tolerance_policy=TolerancePolicy(mode=ComparisonMode.EXACT),
    )


def test_canonical_serialization_and_negative_zero() -> None:
    assert canonical_dumps({"b": 1, "a": -0.0}) == '{"a":0.0,"b":1}'
    assert sha256_canonical({"a": -0.0}) == sha256_canonical({"a": 0.0})


def test_deterministic_digest_and_change_sensitivity() -> None:
    _, ev1 = verify_case(_sample_case(), include_timestamp=False, include_environment=False)
    _, ev2 = verify_case(_sample_case(), include_timestamp=True, include_environment=True)
    # Timestamps and environment do not alter the canonical scientific digest
    assert ev1.canonical_digest == ev2.canonical_digest

    _, ev_changed = verify_case(_sample_case(dep=(1.0, 3.1, 5.0)))
    assert ev_changed.canonical_digest != ev1.canonical_digest


def test_evidence_store_tamper_detection_and_overwrite(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path)
    _, ev = verify_case(_sample_case(), evidence_store=store)

    loaded = store.load("ev-case-001")
    assert loaded.canonical_digest == ev.canonical_digest

    # Overwrite=False must reject
    with pytest.raises(EvidenceIntegrityError, match="already exists"):
        store.save("ev-case-001", ev, overwrite=False)

    # Tamper with stored JSON
    ev_file = tmp_path / "ev-case-001.json"
    data = json.loads(ev_file.read_text(encoding="utf-8"))
    data["classification"] = "FAIL"
    ev_file.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(EvidenceIntegrityError, match="canonical_digest mismatch"):
        store.load("ev-case-001")


def test_evidence_rejects_unsupported_schema_and_missing_fields() -> None:
    _, ev = verify_case(_sample_case())
    d = ev.to_dict()
    d["schema_version"] = "99.0"
    with pytest.raises(EvidenceIntegrityError, match="Unsupported evidence schema_version"):
        verify_evidence_dict(d)

    d_missing = ev.to_dict()
    del d_missing["canonical_digest"]
    with pytest.raises(EvidenceIntegrityError, match="missing required fields"):
        verify_evidence_dict(d_missing)
