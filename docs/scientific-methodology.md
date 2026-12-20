# Scientific Methodology

## Verification Categories

- **Implemented in Phase 1:**
  - `analytical_comparison`: Compares a candidate dataset against a registered closed-form analytical reference.
  - `reference_data_comparison`: Compares a candidate dataset against a supplied reference dataset.
  - `regression_check`: Compares a candidate dataset against a baseline dataset to detect unintended behavioral changes.
- **Reserved (classified `UNSUPPORTED` in Phase 1):**
  - `grid_convergence`, `conservation`, `experimental_validation`, `uncertainty_quantification`.

## Tolerance Equations

Pointwise tolerance evaluation over aligned flat components `(c_i, r_i)`:
- **Exact:** `c_i == r_i` (`atol = 0`, `rtol = 0`).
- **Absolute:** `|c_i - r_i| <= atol` (`rtol = 0`).
- **Relative:** `|c_i - r_i| <= rtol * scale_i`, where `scale_i = |r_i|` for `r_i != 0`, and governed by `zero_reference_policy` when `r_i == 0`.
- **Combined:** `|c_i - r_i| <= atol + rtol * |r_i|`.

## Error Metrics

All norms in Phase 1 are **unweighted discrete** norms (`norm_definition = "unweighted_discrete"`), not continuous physical-domain integrals:
- `max_abs_error` / `linf_norm`: `max_i |c_i - r_i|`
- `l1_norm`: `sum_i |c_i - r_i|`
- `mean_abs_error`: `l1_norm / N`
- `l2_norm`: `sqrt(sum_i (c_i - r_i)^2)` (computed with max-element scaling to avoid overflow/underflow)
- `rmse`: `l2_norm / sqrt(N)`
- `relative_l2_error`: `l2_norm / ||r||_2` when `||r||_2 > 0`, else `None`
- `max_relative_error`: `max |c_i - r_i| / scale_i` under `zero_reference_policy` (`separate`, `scale`, or `reject`).

## Sample Alignment & Unit Policy

- Direct pointwise comparison only; EVVE never silently interpolates, extrapolates, resamples, or reorders datasets.
- Exact unit-string equality is required unless `allow_unit_conversion=True`.
- Affine temperature conversions (`K` <-> `degC`) include explicit `+273.15` / `-273.15` offsets.
- Coordinate-frame-dependent data (`coordinate_frame is not None`) is never automatically unit-converted.

## Floating-Point Limitations

- Computations use IEEE-754 double precision (`float`) and `math.fsum`.
- Exact bitwise identity across all hardware/OS/Python builds is not promised; tolerances should account for numerical conditioning.
