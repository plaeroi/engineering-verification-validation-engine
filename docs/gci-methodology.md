# Grid Convergence Index (GCI) Methodology

Implemented in `evve.core.grid.calculate_gci`:

- **Relative formulation (`f1 != 0`):** `GCI_12 = Fs * |(f1 - f2) / f1| / (r^p - 1)`
- **Absolute formulation (always computed):** `GCI_12_abs = Fs * |f1 - f2| / (r^p - 1)`
- **Safety-factor policy:** Default `Fs = 1.25` is applied **only** when `order_source == "observed"` from a three-grid study (`three_grid_observed=True`). Otherwise, an explicit `safety_factor >= 1.0` is required.
- **Asymptotic-range indicator:** When `f3` is present and both `GCI_12` and `GCI_23` relative values are defined, `asymptotic_range_ratio = GCI_23 / (r^p * GCI_12)` is reported as supporting diagnostic evidence only (not proof of asymptotic convergence).
- **Limitations:** GCI is not a statistically calibrated confidence interval, assumes negligible iterative error, and does not establish physical validation.
