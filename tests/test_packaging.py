"""Packaging and public SDK export tests for EVVE."""

from __future__ import annotations

import evve


def test_public_sdk_exports_and_version() -> None:
    assert evve.__version__ == "0.6.0"
    assert callable(evve.verify_case)
    assert callable(evve.load_verification_case)
    assert callable(evve.verify_evidence_dict)
    assert hasattr(evve, "VerificationCase")
    assert hasattr(evve, "EvidenceStore")
