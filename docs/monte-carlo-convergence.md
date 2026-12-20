# Monte Carlo Convergence & Batch Diagnostics

`MonteCarloPolicy` divides `num_samples` into `num_batches` deterministic batches, reporting per-batch mean/variance, running mean/std/MCSE, and `mean_change` between batches. Target precision is checked via `target_abs_mcse` and `target_rel_mcse`.
