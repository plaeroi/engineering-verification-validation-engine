# First-Order Uncertainty Propagation

Implemented in `evve.core.uncertainty.propagate_uncertainty`:
- Uses local linear Taylor propagation `u_y^2 ≈ J * Sigma * J^T`.
- Trusted built-in models: `sum`, `difference`, `product`, `ratio` (zero-denominator guarded), `linear_combination`, and `explicit_sensitivities`.
- No arbitrary expression strings are evaluated (`eval`/`exec` are never used).
