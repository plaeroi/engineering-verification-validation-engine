# Gaussian-Copula Correlated Sampling

When `CorrelationModel.GAUSSIAN_COPULA` is selected with a `CovarianceMatrix`:
1. The covariance matrix is normalized to a correlation matrix `R` (requiring strictly positive marginal variances).
2. Correlated standard normals `Y = A * Z` (`A * A^T = R`) are transformed via `U_i = Phi(Y_i)`.
3. Declared marginals (`normal`, `uniform`, `triangular`, `empirical`) are obtained via inverse CDF `F_i^(-1)(U_i)`.

Gaussian copula preserves marginal distributions and latent Gaussian correlation structure, but does not model tail dependence.
