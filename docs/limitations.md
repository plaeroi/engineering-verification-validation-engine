# Known Limitations (Phase 1)

## Scientific Limitations

1. **No Grid Convergence / Richardson Extrapolation:** `grid_convergence` is reserved and returns `UNSUPPORTED`.
2. **No Conservation Auditing:** `conservation` is reserved and returns `UNSUPPORTED`.
3. **No Experimental Validation or UQ:** `experimental_validation` and `uncertainty_quantification` are reserved and return `UNSUPPORTED`.
4. **No Spatial/Temporal Interpolation:** Candidate and reference coordinates must align pointwise within `alignment_atol`.
5. **Discrete Unweighted Norms Only:** Phase 1 reports unweighted discrete norms (`unweighted_discrete`), not mesh-weighted continuous integrals.
6. **Conservative Unit Table:** Only explicitly registered units are supported; full dimensional algebra is deferred.
7. **Idealized Analytical References Only:** Five closed-form references (`constant`, `linear`, `quadratic`, `exponential_decay`, `harmonic_oscillator`); `harmonic_oscillator` is strictly undamped.

## Software Limitations

1. **Sample & Payload Bounds:** Datasets are bounded to `100,000` samples and `64` components; JSON inputs are bounded to `10 MiB` and nesting depth `64`.
2. **Integrity vs. Authenticity:** SHA-256 `canonical_digest` detects accidental corruption and casual tampering, but does not provide cryptographic signatures or trusted authorship.
3. **Local Filesystem Store Only:** `EvidenceStore` uses local JSON files; no database or remote storage backend is included in Phase 1.
4. **Static Analysis Tools:** `ruff`, `mypy`, and `build` are configured in `pyproject.toml` and `.github/workflows/ci.yml`; if not installed in an offline local environment, they must be run in CI or an environment with dev dependencies installed.
