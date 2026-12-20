# Validation Metrics

- **Discrepancy:** `d = prediction - observation`.
- **Combined discrepancy uncertainty:** `u_d = sqrt(u_pred^2 + u_obs^2)` (or `sqrt(u_pred^2 + u_obs^2 - 2 * cov)` when `prediction_observation_cov` is supplied).
- **Standardized discrepancy:** `z = d / u_d` when `u_d > 0` (`None` when `u_d == 0`).
- **Aggregate summary:** `mean_signed_discrepancy`, `mean_abs_discrepancy`, `rms_discrepancy`, `max_abs_discrepancy`, `max_relative_discrepancy`, `max_abs_standardized_discrepancy`.
