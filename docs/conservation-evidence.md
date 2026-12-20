# Conservation Evidence (Schema 3.0)

Conservation audit results use `EVIDENCE_SCHEMA_VERSION_V3 = "3.0"` while preserving Phase 1 (`1.0`) and Phase 2 (`2.0`) schemas unchanged.

Each `ConservationResult` records a SHA-256 `evidence_digest` over canonical JSON containing `case_id`, `cv_id`, `conserved_quantity`, `rate_unit`, `classification`, and `diagnostic` (all balance terms, missing boundaries, and unit conversions).
