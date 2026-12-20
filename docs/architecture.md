# EVVE Architecture (Phase 1)

## Layer Responsibilities

EVVE separates typed scientific contracts, numerical computation, reference evaluation, evidence integrity, I/O security, reporting, and CLI:

1. **`evve.contracts`** — Immutable, self-validating dataclasses (`PhysicalQuantity`, `VerificationDataset`, `AnalyticalReferenceSpec`, `TolerancePolicy`, `VerificationCase`, `VerificationResult`, `EvidenceRecord`).
2. **`evve.core`** — Unit compatibility and explicit conversions (`validation.py`), discrete error metrics (`metrics.py`), pointwise tolerance evaluation (`comparison.py`), and deterministic case execution (`engine.py`).
3. **`evve.references`** — Registered deterministic analytical reference functions (`analytical.py`) and lookup/evaluation registry (`registry.py`).
4. **`evve.evidence`** — Canonical JSON normalization (`canonical.py`), SHA-256 hashing (`hashing.py`), evidence construction and verification (`manifest.py`), and atomic local filesystem storage (`store.py`).
5. **`evve.io`** — Resource-bounded JSON parsing, path/symlink validation, atomic writes (`safety.py`), and strict versioned case schema parsing (`json_io.py`).
6. **`evve.reporting`** — Deterministic JSON (`json_report.py`) and human-readable text (`text_report.py`) formatters.
7. **`evve.cli`** — `argparse` CLI with stable process exit codes (`0`–`5`).

## Verification Pipeline

`verify_case(case)` executes in deterministic order:
1. Compute `candidate_digest` from canonical dataset representation.
2. Check if `case.category` is implemented in Phase 1; if reserved, return `UNSUPPORTED`.
3. Enforce duplicate/sorted coordinate policies on candidate (and reference dataset if applicable).
4. Resolve analytical reference (converting independent coordinates only if `allow_unit_conversion=True` and frame-independent) or reference dataset.
5. Validate frame compatibility, component shapes, sample counts, unit compatibility, and pointwise coordinate alignment (`|c_x - r_x| <= alignment_atol`).
6. Compute unweighted discrete `ErrorMetrics`.
7. Evaluate pointwise tolerances (`exact`, `absolute`, `relative`, `combined`).
8. Classify outcome (`PASS`, `FAIL`, `INCONCLUSIVE`, `ERROR`).
9. Construct `EvidenceRecord` with SHA-256 `canonical_digest` (excluding volatile timestamps/environment).

## Extension Strategy

- New analytical references can be added to `evve.references.analytical.BUILTIN_REFERENCES` with explicit parameter/domain validators.
- Future verification categories (`grid_convergence`, `conservation`, `experimental_validation`, `uncertainty_quantification`) are already reserved in `VerificationCategory` and can be implemented as dedicated core modules without breaking Phase 1 schemas.
