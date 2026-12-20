# Richardson Extrapolation

Implemented in `evve.core.grid.richardson_extrapolate(f1, f2, r, order)`:

- Formula: `f_ext = f1 + (f1 - f2) / (r^p - 1)`
- Estimated fine-grid discretization error: `e_1 = f_ext - f1`
- Relative estimated error: `|e_1 / f1|` when `f1 != 0`, else `None` (never divides by zero).
- Rejects `r <= 1.0`, non-finite or non-positive `order`, and singular denominators `|r^p - 1| <= 1e-12`.
- When `assumed_order` is used instead of an observed order, `order_source="assumed"` is explicitly recorded with a warning.
