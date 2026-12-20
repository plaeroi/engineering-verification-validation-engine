# Autocorrelation & Effective Sample Size

`estimate_effective_sample_size` uses the biased sample ACF (`denom = n`) and initial positive sequence truncation (stopping at the first lag `k >= 1` where `rho_k <= 0`):
```
n_eff = max(1, min(n, n / (1 + 2 * sum_{k=1}^{K} rho_k)))
```
For stationary `AR(1)` with `rho = 0.5`, `n_eff` approaches `n / 3` asymptotically.
