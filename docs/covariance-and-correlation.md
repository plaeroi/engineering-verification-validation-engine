# Covariance & Correlation

`CovarianceMatrix` validates:
- Square `N x N` (`N <= 64`) with finite entries and unique `variable_names`.
- Symmetry within `psd_tol` (`1e-12` default).
- Non-negative diagonal variances and Cauchy-Schwarz correlation bounds (`|cov_ij| <= sqrt(var_i * var_j)`).
- Positive semidefiniteness via pivoted `LDL^T` decomposition.

Components marked `correlated=True` without a `CovarianceMatrix` return `UNSUPPORTED` rather than assuming independence.
