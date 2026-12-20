# Unequal-Ratio Grid Convergence

When `RefinementStudy.allow_unequal_ratios=True` (or via `estimate_unequal_ratio_order`), EVVE solves:
```
(r23^p - 1) / (1 - r12^(-p)) = (f3 - f2) / (f2 - f1)
```
using safeguarded bracketed bisection (`[1e-6, 50.0]`, `max_iter=200`, `tol=1e-12`, `math.expm1`). A positive root exists iff `(f3 - f2)/(f2 - f1) > ln(r23)/ln(r12)`. Richardson extrapolation is computed using `r12`, while generalized GCI is explicitly marked `UNSUPPORTED`.
