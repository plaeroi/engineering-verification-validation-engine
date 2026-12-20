# Correlated Sampling

For multivariate normal inputs with a validated `CovarianceMatrix`, EVVE computes a Cholesky/PSD factor `A` (`A * A^T = Sigma`) so `X = mu + A * Z` with `Z ~ N(0, I)`. Correlated non-Gaussian sampling is explicitly `UNSUPPORTED` in Phase 5.
