# Type A & Type B Uncertainty Evaluation

- **Type A (`evaluate_type_a_uncertainty`):** For `n >= 2` independent repeated observations:
  `x_bar = (1/n) sum(x_i)`, `s = sqrt(sum((x_i - x_bar)^2) / (n - 1))`, `u_A = s / sqrt(n)` (`dof = n - 1`). Autocorrelated time-series Type A evaluation is explicitly `UNSUPPORTED`.
- **Type B (`evaluate_type_b_uncertainty`):**
  - `normal`: `u = sigma`
  - `uniform` over `[-a, +a]`: `u = a / sqrt(3)`
  - `triangular` over `[-a, +a]`: `u = a / sqrt(6)`
