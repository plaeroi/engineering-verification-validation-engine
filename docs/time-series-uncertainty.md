# Correlated Time-Series Uncertainty

Implemented in `evve.core.time_series.analyze_time_series_uncertainty`:
- Requires regular sampling (irregular timestamps return `UNSUPPORTED`) and `n >= min_samples`.
- Evaluates half-series mean drift and variance ratio as stationarity diagnostics; nonstationary series return `INCONCLUSIVE` when `fail_on_nonstationary=True`.
- Computes `u_mean ≈ s / sqrt(n_eff)`.
