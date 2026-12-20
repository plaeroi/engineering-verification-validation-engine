# CLI Reference

## Commands

- `evve --version` — Print EVVE version (`evve 0.1.0`).
- `evve references list [--json]` — List all registered analytical references.
- `evve references inspect <reference_id> [--json]` — Show full metadata, assumptions, domain, and unit policy for a reference.
- `evve verify <case_path> [--json] [--evidence-dir <dir>] [--output <report_path>]` — Run a verification case JSON file.
- `evve evidence verify <evidence_path> [--json]` — Verify an evidence JSON file's schema and SHA-256 `canonical_digest`.
- `evve schema show` — Print the versioned JSON schema (`1.0`) for verification cases.
- `evve doctor [--json]` — Display runtime environment, Python version, registered references, and supported unit count.

## Exit Codes

| Exit Code | Meaning |
| --- | --- |
| `0` | `PASS` or successful non-verification command |
| `1` | `FAIL` (verification criteria not satisfied) |
| `2` | `INCONCLUSIVE` (insufficient evidence / undefined relative metric across all samples) |
| `3` | `UNSUPPORTED` (reserved category or unimplemented feature) |
| `4` | `ERROR` (invalid input, contract/unit/alignment/tolerance/integrity failure, or CLI parse error) |
| `5` | Operational I/O or OS error |
