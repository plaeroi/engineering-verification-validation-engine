"""Evidence and provenance subsystem for EVVE."""

from evve.evidence.canonical import canonical_dumps, normalize_for_canonical
from evve.evidence.hashing import hash_analytical_spec, hash_dataset, sha256_canonical
from evve.evidence.manifest import build_evidence_record, verify_evidence_dict
from evve.evidence.store import EvidenceStore

__all__ = [
    "EvidenceStore",
    "build_evidence_record",
    "canonical_dumps",
    "hash_analytical_spec",
    "hash_dataset",
    "normalize_for_canonical",
    "sha256_canonical",
    "verify_evidence_dict",
]
