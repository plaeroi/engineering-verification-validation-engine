# Residual Diagnostics

Implemented in `evve.core.convergence.analyze_residual_history(history, policy)`:

- **Normalization:** `none`, `initial` (divide by `|r_0| != 0`), or `scale` (divide by positive `normalization_scale`).
- **Metrics:** `initial_residual`, `final_residual`, `min_residual`, `max_residual`, `absolute_reduction`, `reduction_ratio`, `log10_reduction = log10(r_init / r_final)` (omitted if any endpoint is zero), `geometric_mean_reduction_factor`, `recent_window_slope` (OLS slope of `log10(|r|)` vs iteration), `recent_window_variability`, `threshold_crossings`, `zero_residual_count`.
- **Diagnostics:**
  - `DIVERGING`: sustained positive `recent_window_slope >= divergence_slope_tol` over `window_size`.
  - `OSCILLATING`: `>= oscillation_sign_changes_min` sign reversals (signed series) or non-trivial magnitude direction reversals.
  - `STAGNATING`: `|recent_window_slope| <= stagnation_slope_tol` over `window_size` without meeting thresholds.
  - `CONVERGED` / `NOT_CONVERGED` / `INCONCLUSIVE` (when no thresholds are configured).
- **Aggregation:** All `required=True` series must converge for global `PASS`.
