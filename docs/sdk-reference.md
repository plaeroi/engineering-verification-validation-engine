# SDK Reference

## Primary Entry Points

- `evve.load_verification_case(path: Path, *, base_dir: Path | None = None) -> VerificationCase`
- `evve.parse_verification_case(data: Any) -> VerificationCase`
- `evve.verify_case(case: VerificationCase, *, registry=DEFAULT_REGISTRY, evidence_store=None, include_timestamp=True, include_environment=True, raise_on_error=False) -> tuple[VerificationResult, EvidenceRecord]`
- `evve.EvidenceStore(root_dir: Path)` with `.save(evidence_id, record, overwrite=False)`, `.load(evidence_id)`, and `.verify_file(path)`
- `evve.verify_evidence_dict(data: Mapping[str, Any]) -> EvidenceRecord`

## Typed Exceptions (`evve.exceptions`)

All EVVE exceptions inherit from `EVVEError` and expose `.code`, `.message`, and `.details`:
- `ContractError` (`EVVE_INVALID_CONTRACT`)
- `ToleranceError` (`EVVE_INVALID_TOLERANCE`)
- `UnsupportedUnitError` (`EVVE_UNSUPPORTED_UNIT`)
- `UnitMismatchError` (`EVVE_UNIT_MISMATCH`)
- `AlignmentError` (`EVVE_ALIGNMENT_FAILURE`)
- `UnknownReferenceError` (`EVVE_UNKNOWN_REFERENCE`)
- `UnsupportedDomainError` (`EVVE_UNSUPPORTED_DOMAIN`)
- `EvidenceIntegrityError` (`EVVE_EVIDENCE_INTEGRITY_FAILURE`)
- `UnsafeInputError` (`EVVE_UNSAFE_INPUT`)
- `ResourceLimitError` (`EVVE_RESOURCE_LIMIT_EXCEEDED`)
- `UnsupportedVerificationError` (`EVVE_UNSUPPORTED_VERIFICATION`)
