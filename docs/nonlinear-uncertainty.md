# Nonlinear Uncertainty Propagation

`compare_uncertainty_methods` compares first-order Taylor propagation (`u_y^2 ≈ J * Sigma * J^T`) against deterministic Monte Carlo propagation across trusted built-in models (`sum`, `difference`, `product`, `ratio`, `linear_combination`).

For `Z = X * Y` with independent `X ~ N(2, 0.1^2)` and `Y ~ N(3, 0.2^2)`, first-order gives `u = 0.5` while exact `SD(Z) = sqrt(0.2504) ≈ 0.5004`. Ratio-domain failures (`x2 == 0`) either reject the run (`reject_run`) or mark the estimate `INCONCLUSIVE` (`record_incomplete`).
