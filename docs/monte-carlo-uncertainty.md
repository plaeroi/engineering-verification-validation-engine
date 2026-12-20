# Monte Carlo Uncertainty Propagation

Implemented in `evve.core.monte_carlo.run_monte_carlo`:
- **PRNG:** Explicit isolated `random.Random(seed)` (`python_stdlib_mt19937`, `v1.0`), no global state or wall-clock seeding.
- **Distributions:** `normal`, `uniform`, symmetric `triangular`, and `empirical`.
- **Statistics:** Online Welford/Pebay moments (`mean`, `std`, `mcse`, `skewness`, `min`, `max`) and Hyndman & Fan Type 7 linear-interpolated empirical quantiles.
- Empirical quantiles characterize output dispersion and are not confidence intervals for the mean.
