# Scientific Limitations (v0.5.0)

1. Constant-ratio GCI is supported for uniform refinement ratios; unequal refinement ratios support observed order and Richardson extrapolation (`allow_unequal_ratios=True`) while generalized GCI remains `UNSUPPORTED`.
2. Anisotropic or locally adapted meshes are not adequately characterized by a single scalar `h`.
3. Iterative solver error is assumed negligible unless separately bounded.
4. GCI and Richardson extrapolation assume asymptotic behavior (`f(h) = f_exact + C h^p + ...`).
5. Conservation auditing assumes face-average constant flux and constant volumetric source density when density modes are used.
6. Conservation algebraic closure does not establish thermodynamic completeness or physical validation.
7. Correlated non-Gaussian sampling uses a Gaussian copula (`correlation_model="gaussian_copula"`), which preserves marginals and latent Gaussian correlation but does not model tail dependence or non-Gaussian copulas.
8. Deterministic `qmc_halton` has no single-run random variance (`mcse=None`); use `rqmc_halton` for replicate-based QMC standard error estimation.
9. Time-series uncertainty requires regularly spaced observations; irregular timestamps are `UNSUPPORTED` and nonstationary series default to `INCONCLUSIVE`.
10. Validation `PASS` indicates agreement under declared conditions and uncertainty assumptions only—not universal model validity or regulatory certification.
11. No spatial/temporal interpolation for dataset or validation condition comparisons.
