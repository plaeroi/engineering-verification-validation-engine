# Evidence Schema Evolution

- **Schema `1.0` (Phase 1):** Preserved unchanged for `VerificationCase` execution records (`EvidenceRecord`, `verify_evidence_dict`).
- **Schema `3.0` (Phase 3):** Conservation audit records (`EVIDENCE_SCHEMA_VERSION_V3 = "3.0"`).
- **Schema `4.0` (Phase 4):** Experimental validation records (`EVIDENCE_SCHEMA_VERSION_V4 = "4.0"`).
- **Schema `5.0` (Phase 5):** Monte Carlo, nonlinear comparison, and time-series uncertainty records (`EVIDENCE_SCHEMA_VERSION_V5 = "5.0"`), recording PRNG algorithm/version, seed, batch diagnostics, and ACF/ESS parameters.
- **Schema `6.0` (Phase 6):** Adds `sampling_strategy`, `correlation_model`, `num_replicates`, `rqmc_replicate_means`, and `ess_method` (`EVIDENCE_SCHEMA_VERSION_V6 = "6.0"`).
- SHA-256 `evidence_digest` establishes content integrity identification only, not cryptographic authorship.
