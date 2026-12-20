# Data Contracts

EVVE enforces strict immutable contracts in `evve.contracts`:

- **`PhysicalQuantity`**: Finite scalar or bounded 1D tuple (`<= 100,000` samples), non-empty `unit`, `name`, optional `coordinate_frame` and `provenance_ref`. Rejects `bool`, `NaN`, `Inf`.
- **`VerificationDataset`**: Non-empty `independent` (1D) and `dependent` (1D scalar or 2D `N x K` components, `K <= 64`) of equal length, explicit units, optional `component_labels`, explicit `allow_duplicates` (default `False`) and `require_sorted` (default `False`).
- **`AnalyticalReferenceSpec`**: Registered `reference_id`, finite `parameters`, `independent_unit`, `output_unit`, optional `domain_min`/`domain_max`, `assumptions`, `provenance`.
- **`TolerancePolicy`**: `mode` (`exact`, `absolute`, `relative`, `combined`), non-negative finite `atol`, `rtol`, `alignment_atol`, `zero_reference_policy` (`reject`, `scale`, `separate`), optional `reference_scale > 0`.
- **`VerificationCase`**: `case_id`, `case_name`, `category`, `candidate`, `analytical_reference` or `reference_dataset`, `comparison_policy`, `tolerance_policy`, `required_evidence`.
- **`VerificationResult`**: `classification` (`PASS`, `FAIL`, `INCONCLUSIVE`, `UNSUPPORTED`, `ERROR`), `metrics`, point counts, `warnings`, `error_code`, `error_message`, `evidence_id`, `evidence_digest`.
- **`EvidenceRecord`**: Versioned (`schema_version = "1.0"`) canonical scientific payload + SHA-256 `canonical_digest`, with volatile `timestamp_utc` and `environment` separated from the digest.
