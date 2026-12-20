# Changelog

All notable changes to EVVE will be documented in this file.

## [0.6.0] - 2026-12-13

### Added
- **Effective Sample Size (`ESSMethod`) hardening:** Added `geyer_paired_positive` and `bartlett_taper` alongside conservative `initial_positive_sequence`, with explicit warnings when negative lag-1 autocorrelation is conservatively truncated or when Bartlett-tapered `n_eff > n`.
- **Latin Hypercube Sampling (`lhs`)** with per-dimension stratification and permutation.
- **Deterministic Halton QMC (`qmc_halton`)** with prime-base radical inverse and explicit `mcse=None`.
- **Randomized QMC (`rqmc_halton`)** using independent Cranley-Patterson shifted replicates (`num_replicates`) with replicate-based `mcse`.
- **Gaussian-copula correlated non-Gaussian sampling (`gaussian_copula`)** preserving declared marginals and latent Gaussian correlation structure.
- Evidence schema `6.0` (`EVIDENCE_SCHEMA_VERSION_V6`), v0.5.0 scientific audit report, documentation, and synthetic examples.

## [0.5.0] - 2026-12-13

### Fixed
- **Covariance variable-name alignment:** `combine_uncertainties` now validates that `CovarianceMatrix.variable_names` matches `component_ids` and maps covariance indices by name.

### Added
- Deterministic Monte Carlo propagation (`run_monte_carlo`, `analyze_monte_carlo_convergence`, `compare_uncertainty_methods`) using isolated `random.Random(seed)` (`python_stdlib_mt19937`), supporting `normal`, `uniform`, `triangular`, `empirical`, correlated multivariate normal sampling, streaming Welford/Pebay moments, Type 7 empirical quantiles, and batch convergence diagnostics.
- Generalized unequal-ratio grid order solver (`estimate_unequal_ratio_order`) via safeguarded bisection (`math.expm1`), integrated into `verify_refinement_study` (`allow_unequal_ratios=True`) with explicit `EVVE_UNEQUAL_RATIO_GCI_UNSUPPORTED`.
- Correlated time-series uncertainty (`analyze_time_series_uncertainty`, `estimate_effective_sample_size`) with biased sample ACF, initial positive sequence truncation, and half-series stationarity diagnostics.
- Schema `5.0` JSON parsers (`load_monte_carlo_input`, `load_time_series_input`), CLI commands (`evve uncertainty monte-carlo`, `evve uncertainty compare-methods`, `evve timeseries analyze`), v0.4.0 audit report, documentation, and synthetic examples.

## [0.4.0] - 2026-12-13

### Added
- Experimental validation contracts (`ExperimentalObservation`, `SimulationPrediction`, `ValidationCondition`, `ValidationPolicy`, `ValidationCase`, `ValidationResult`, `PointwiseValidationMetric`, `ValidationMetricSummary`).
- Metrology uncertainty contracts and evaluators: Type A (`evaluate_type_a_uncertainty`), Type B (`evaluate_type_b_uncertainty` for Normal, Uniform, Triangular), uncertainty budgets (`combine_uncertainties`), covariance validation (`CovarianceMatrix`, `validate_covariance_matrix` with pivoted `LDL^T` PSD check), and first-order propagation (`propagate_uncertainty` for `sum`, `difference`, `product`, `ratio`, `linear_combination`, `explicit_sensitivities`).
- Model-to-experiment validation engine (`compare_prediction_to_experiment`, `validate_experimental_case`) with strict condition/sampling/frame alignment, covariance-aware discrepancy uncertainty, and schema `4.0` SHA-256 evidence digests.
- CLI commands (`evve uncertainty type-a`, `evve uncertainty budget`, `evve uncertainty propagate`, `evve validation compare`, `evve validation examples`).
- Expanded v0.3.0 conservation test suite, v0.3.0 scientific audit, Phase 4 documentation, and synthetic examples.

## [0.3.0] - 2026-12-13

### Fixed
- **GCI asymptotic-range normalization:** `calculate_gci` now computes `asymptotic_range_ratio` using consistently normalized absolute GCIs (`GCI_23_abs / (r^p * GCI_12_abs)`), yielding `1.0` for exact leading-order sequences and guarding near-zero `GCI_12_abs`.
- **Convergence diagnostic suppression:** `analyze_residual_history` now emits explicit warnings when a threshold-satisfying series exhibits oscillation or stagnation, and supports `require_stable_convergence=True`.

### Added
- Conservation contracts (`ConservedQuantity`, `ControlVolume`, `BoundaryFlux`, `SourceTerm`, `StorageTerm`, `ConservationPolicy`, `ConservationCase`, `ConservationResult`, `PhysicalConsistencyResult`).
- Conservation audit engine (`audit_conservation`, `check_physical_consistency`, `integrate_boundary_flux`, `integrate_source_term`, `validate_control_volume`) supporting mass, energy, and scalar balances in steady and transient regimes.
- Dimensional conservation unit extensions (`m^2`, `cm^2`, `m^3`, `kg/s`, `g/s`, `W`, `J/s`, flux densities, volumetric source densities).
- Schema `3.0` JSON parser (`load_conservation_case`, `parse_conservation_case`) and CLI commands (`evve conservation analyze`, `evve conservation validate`, `evve conservation examples`).
- v0.2.0 scientific audit report, conservation documentation, and synthetic conservation examples.

## [0.2.0] - 2026-12-13

### Added
- Iterative residual-history contracts (`ResidualSeries`, `ResidualHistory`, `ConvergencePolicy`, `ConvergenceResult`) and analyzer (`analyze_residual_history`) with stagnation, oscillation, and divergence detection.
- Grid refinement contracts (`MeshResolution`, `QuantityOfInterest`, `RefinementLevel`, `RefinementStudy`, `ObservedOrderResult`, `RichardsonResult`, `GCIResult`, `GridVerificationReport`).
- Constant-ratio observed-order estimation (`estimate_observed_order`), Richardson extrapolation (`richardson_extrapolate`), Grid Convergence Index (`calculate_gci`), and full study verification (`verify_refinement_study`).
- Schema `2.0` JSON parsers (`load_convergence_input`, `load_refinement_study`) and CLI commands (`evve convergence analyze`, `evve grid analyze`, `evve grid references`).
- Synthetic residual and grid-refinement examples and methodology documentation.

## [0.1.0] - 2026-12-13

### Added
- Phase 1 scientific data contracts (`PhysicalQuantity`, `VerificationDataset`, `AnalyticalReferenceSpec`, `TolerancePolicy`, `VerificationCase`, `VerificationResult`, `EvidenceRecord`).
- Conservative unit compatibility and explicit conversion table (including affine temperature `K` <-> `degC` and frame-dependent conversion rejection).
- Direct pointwise dataset alignment and unweighted discrete error metrics (`max_abs_error`, `mean_abs_error`, `rmse`, `l1_norm`, `l2_norm`, `linf_norm`, `relative_l2_error`, `max_relative_error`).
- Deterministic analytical reference registry (`constant`, `linear`, `quadratic`, `exponential_decay`, `harmonic_oscillator`).
- Verification execution engine (`verify_case`) with 5 explicit classifications (`PASS`, `FAIL`, `INCONCLUSIVE`, `UNSUPPORTED`, `ERROR`).
- Canonical JSON serialization, SHA-256 evidence digesting, and atomic local `EvidenceStore`.
- Strict versioned JSON schema parser and input security guards.
- CLI (`evve`) with stable exit codes (`0`–`5`).
