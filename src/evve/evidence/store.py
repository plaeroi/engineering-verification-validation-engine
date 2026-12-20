"""Local filesystem evidence store with atomic writes and integrity verification."""

from __future__ import annotations

import json
from pathlib import Path

from evve.contracts.evidence import EvidenceRecord
from evve.evidence.manifest import verify_evidence_dict
from evve.exceptions import EvidenceIntegrityError
from evve.io.safety import (
    atomic_write_text,
    safe_read_json_file,
    validate_safe_identifier,
    validate_safe_input_path,
)


class EvidenceStore:
    """Local filesystem store for tamper-evident EVVE evidence records."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)

    def _target_path(self, evidence_id: str) -> Path:
        safe_id = validate_safe_identifier(evidence_id, "evidence_id")
        return self.root_dir / f"{safe_id}.json"

    def save(self, evidence_id: str, record: EvidenceRecord, *, overwrite: bool = False) -> Path:
        """Persist an EvidenceRecord atomically with explicit overwrite policy."""
        target = self._target_path(evidence_id)
        validate_safe_input_path(target, base_dir=self.root_dir)
        if target.exists() and not overwrite:
            raise EvidenceIntegrityError(
                f"Evidence record '{evidence_id}' already exists and overwrite is False.",
                details={"evidence_id": evidence_id, "path": str(target)},
            )
        serialized = json.dumps(record.to_dict(), indent=2, sort_keys=True, ensure_ascii=False)
        return atomic_write_text(
            target,
            serialized + "\n",
            overwrite=overwrite,
            base_dir=self.root_dir,
        )

    def load(self, evidence_id: str) -> EvidenceRecord:
        """Load and integrity-verify an EvidenceRecord by ID."""
        target = self._target_path(evidence_id)
        return self.verify_file(target, enforce_base_dir=True)

    def verify_file(self, path: Path, *, enforce_base_dir: bool = False) -> EvidenceRecord:
        """Read an evidence JSON file and verify its canonical SHA-256 digest."""
        base = self.root_dir if enforce_base_dir else None
        data = safe_read_json_file(path, base_dir=base)
        return verify_evidence_dict(data)
