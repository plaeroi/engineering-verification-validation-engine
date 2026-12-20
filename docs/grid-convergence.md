# Grid Convergence & Observed Order

Implemented in `evve.core.grid`:

- Levels are validated for identical `qoi.unit`, `qoi.definition`, `mesh.dimension`, and compatible `solver_config_id`, then sorted strictly fine-to-coarse (`h1 < h2 < h3 ...`).
- **Effective spacing:** Explicit `spacing` `h`, or `h = (domain_measure / cell_count)^(1/d)` when both `domain_measure` and `cell_count` are supplied.
- **Constant-ratio observed order (`estimate_observed_order`):**
  For `r12 = h2 / h1`, `r23 = h3 / h2` agreeing within `refinement_ratio_tol`:
  `p = ln((f3 - f2) / (f2 - f1)) / ln(r)`
- **Pattern classification:**
  - `MONOTONIC`: `(f3 - f2) / (f2 - f1) > 1.0`.
  - `OSCILLATORY`: `(f3 - f2) / (f2 - f1) < 0.0` (returns `INCONCLUSIVE`; never silently takes `abs`).
  - `DIVERGENT`: `0 < (f3 - f2) / (f2 - f1) <= 1.0` (returns `FAIL`).
  - `INDETERMINATE`: zero or roundoff-dominated differences.
  - Unequal refinement ratios (`r12 != r23`): explicitly classified `UNSUPPORTED`.
