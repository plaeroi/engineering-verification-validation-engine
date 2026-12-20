# Control-Volume Balances

Implemented in `evve.core.conservation.audit_conservation(case)`:

- **Steady-state:** Requires `steady_state=True`; `storage_rate = 0` (recorded as an explicit assumption).
- **Transient:** Requires `steady_state=False` and an explicit `StorageTerm` (`explicit_rate` or `backward_difference` `(Q_new - Q_old)/dt`). Missing transient storage classifies as `INCONCLUSIVE`.
- **Stable summation:** Uses `math.fsum` for boundary fluxes, sources, and final residual `R`.
- **Acceptance criterion:** `|R| <= atol + rtol * Q_scale`, where `Q_scale` is governed by `BalanceNormalization` (`max_abs_term`, `sum_abs_terms`, `characteristic_rate`, or `none`).
