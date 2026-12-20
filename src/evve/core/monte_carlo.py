"""Deterministic Monte Carlo, LHS, Halton QMC, RQMC, and Gaussian-copula UQ for EVVE v0.6.0."""

from __future__ import annotations

import bisect
import math
import random
from collections.abc import Sequence

from evve.contracts._validators import validate_finite_float
from evve.contracts.convergence import NumericalAssumption, VerificationWarning
from evve.contracts.evidence import EVIDENCE_SCHEMA_VERSION_V6
from evve.contracts.monte_carlo import (
    MAX_MC_VARIABLES,
    CorrelationModel,
    MCDistributionKind,
    MCFailurePolicy,
    MethodComparisonResult,
    MonteCarloBatchDiagnostic,
    MonteCarloDiagnostics,
    MonteCarloInput,
    MonteCarloPolicy,
    MonteCarloResult,
    MonteCarloSummary,
    SamplingStrategy,
)
from evve.contracts.results import ResultClassification
from evve.contracts.validation import CovarianceMatrix, MeasurementModelId
from evve.core.uncertainty import propagate_uncertainty, validate_covariance_matrix
from evve.evidence.hashing import sha256_canonical
from evve.exceptions import (
    ContractError,
    EVVEError,
    ResourceLimitError,
    UnsupportedVerificationError,
)

PRNG_ALGORITHM = "python_stdlib_mt19937"
PRNG_VERSION = "1.0"
QUANTILE_METHOD = "hyndman_fan_type7_linear"
_SQRT2 = math.sqrt(2.0)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / _SQRT2))


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation to the inverse standard normal CDF."""
    p_clamped = min(max(p, 1e-15), 1.0 - 1e-15)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p_clamped < p_low:
        q = math.sqrt(-2.0 * math.log(p_clamped))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p_clamped <= p_high:
        q = p_clamped - 0.5
        r = q * q
        return ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p_clamped))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _first_n_primes(count: int) -> tuple[int, ...]:
    primes: list[int] = []
    cand = 2
    while len(primes) < count:
        if all(cand % p != 0 for p in primes if p * p <= cand):
            primes.append(cand)
        cand += 1
    return tuple(primes)


def _radical_inverse(index: int, base: int) -> float:
    f = 1.0
    r = 0.0
    i = index
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def _cholesky_or_psd_factor(cov: CovarianceMatrix) -> list[list[float]]:
    """Compute matrix A such that A * A^T = Sigma for symmetric PSD Sigma."""
    validate_covariance_matrix(cov)
    n = len(cov.variable_names)
    m = [list(row) for row in cov.matrix]
    l_mat = [[0.0] * n for _ in range(n)]
    tol = cov.psd_tol * max((abs(m[i][i]) for i in range(n)), default=1.0)
    tol = max(tol, cov.psd_tol)

    for i in range(n):
        for j in range(i + 1):
            s = math.fsum(l_mat[i][k] * l_mat[j][k] for k in range(j))
            if i == j:
                diag = m[i][i] - s
                l_mat[i][j] = 0.0 if diag <= tol else math.sqrt(diag)
            else:
                l_mat[i][j] = ((m[i][j] - s) / l_mat[j][j]) if l_mat[j][j] > 0.0 else 0.0
    return l_mat


def _covariance_to_correlation(cov: CovarianceMatrix) -> CovarianceMatrix:
    """Convert a CovarianceMatrix to a correlation matrix for Gaussian-copula sampling."""
    validate_covariance_matrix(cov)
    n = len(cov.variable_names)
    stds = [math.sqrt(cov.matrix[i][i]) for i in range(n)]
    if any(s <= 0.0 for s in stds):
        raise ContractError(
            "Gaussian-copula correlation requires strictly positive marginal variances."
        )
    corr_rows = tuple(
        tuple(1.0 if i == j else cov.matrix[i][j] / (stds[i] * stds[j]) for j in range(n))
        for i in range(n)
    )
    return CovarianceMatrix(
        variable_names=cov.variable_names,
        matrix=corr_rows,
        unit="1",
        psd_tol=cov.psd_tol,
    )


def _build_empirical_cdf(inp: MonteCarloInput) -> tuple[tuple[float, ...], tuple[float, ...]]:
    assert inp.empirical_values is not None
    vals = inp.empirical_values
    n = len(vals)
    probs = inp.empirical_probs if inp.empirical_probs is not None else tuple(1.0 / n for _ in vals)
    cdf: list[float] = []
    acc = 0.0
    for p in probs:
        acc += p
        cdf.append(acc)
    cdf[-1] = 1.0
    return vals, tuple(cdf)


def _inverse_marginal(
    inp: MonteCarloInput,
    u: float,
    emp_cache: dict[str, tuple[tuple[float, ...], tuple[float, ...]]],
) -> float:
    if inp.distribution == MCDistributionKind.NORMAL:
        assert inp.mean is not None and inp.std is not None
        return inp.mean if inp.std == 0.0 else inp.mean + inp.std * _norm_ppf(u)
    if inp.distribution == MCDistributionKind.UNIFORM:
        assert inp.low is not None and inp.high is not None
        return inp.low + (inp.high - inp.low) * u
    if inp.distribution == MCDistributionKind.TRIANGULAR:
        assert inp.center is not None and inp.half_width is not None
        a = inp.half_width
        if u < 0.5:
            return inp.center - a + a * math.sqrt(2.0 * u)
        return inp.center + a - a * math.sqrt(2.0 * (1.0 - u))
    vals, cdf = emp_cache[inp.variable_id]
    idx = bisect.bisect_left(cdf, u)
    if idx >= len(vals):
        idx = len(vals) - 1
    return vals[idx]


def _evaluate_model_sample(
    model: MeasurementModelId,
    xs: list[float],
    weights: Sequence[float] | None,
) -> float:
    if model == MeasurementModelId.SUM:
        val = math.fsum(xs)
    elif model == MeasurementModelId.DIFFERENCE:
        if len(xs) != 2:
            raise ContractError("DIFFERENCE model requires 2 inputs.")
        val = xs[0] - xs[1]
    elif model == MeasurementModelId.PRODUCT:
        val = math.prod(xs)
    elif model == MeasurementModelId.RATIO:
        if len(xs) != 2:
            raise ContractError("RATIO model requires 2 inputs.")
        if xs[1] == 0.0:
            raise ZeroDivisionError("Zero denominator in RATIO model.")
        val = xs[0] / xs[1]
    elif model == MeasurementModelId.LINEAR_COMBINATION:
        assert weights is not None
        val = math.fsum(w * x for w, x in zip(weights, xs, strict=True))
    else:
        raise UnsupportedVerificationError(f"Model {model.value!r} not supported in Monte Carlo.")
    if not math.isfinite(val):
        raise ValueError("Non-finite model output.")
    return val


def _empirical_quantile(sorted_vals: list[float], q: float) -> float:
    """Hyndman & Fan Type 7 linear-interpolated empirical quantile."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _generate_unit_samples(
    n_samples: int,
    dim: int,
    policy: MonteCarloPolicy,
    rng: random.Random,
) -> tuple[list[list[float]], list[int] | None]:
    """Generate unit-hypercube samples in (0, 1)^dim and optional replicate lengths."""
    if policy.sampling_strategy == SamplingStrategy.PSEUDORANDOM:
        pts = [[rng.random() for _ in range(dim)] for _ in range(n_samples)]
        return pts, None

    if policy.sampling_strategy == SamplingStrategy.LHS:
        cols: list[list[float]] = []
        for _ in range(dim):
            col = [(k + rng.random()) / n_samples for k in range(n_samples)]
            rng.shuffle(col)
            cols.append(col)
        pts = [[cols[j][i] for j in range(dim)] for i in range(n_samples)]
        return pts, None

    primes = _first_n_primes(dim)
    if policy.sampling_strategy == SamplingStrategy.QMC_HALTON:
        pts = [
            [_radical_inverse(policy.skip_halton + i, primes[j]) for j in range(dim)]
            for i in range(n_samples)
        ]
        return pts, None

    # RQMC_HALTON: R independent Cranley-Patterson shifted Halton replicates
    r_count = policy.num_replicates
    if n_samples < r_count:
        raise ContractError(
            f"RQMC_HALTON requires num_samples ({n_samples}) >= num_replicates ({r_count})."
        )
    base_n, rem = divmod(n_samples, r_count)
    rep_sizes = [base_n + (1 if r < rem else 0) for r in range(r_count)]
    pts = []
    for sz in rep_sizes:
        shift = [rng.random() for _ in range(dim)]
        for i in range(sz):
            pts.append(
                [
                    (_radical_inverse(policy.skip_halton + i, primes[j]) + shift[j]) % 1.0
                    for j in range(dim)
                ]
            )
    return pts, rep_sizes


def run_monte_carlo(
    run_id: str,
    model_id: MeasurementModelId | str,
    inputs: Sequence[MonteCarloInput],
    policy: MonteCarloPolicy,
    *,
    covariance: CovarianceMatrix | None = None,
    weights: Sequence[float] | None = None,
    output_unit: str = "1",
) -> MonteCarloResult:
    """Run deterministic Monte Carlo, LHS, Halton QMC, or RQMC uncertainty propagation."""
    try:
        try:
            model = (
                model_id
                if isinstance(model_id, MeasurementModelId)
                else MeasurementModelId(model_id)
            )
        except ValueError as exc:
            raise UnsupportedVerificationError(f"Unsupported model_id: {model_id!r}.") from exc

        if len(inputs) == 0:
            raise ContractError("At least one MonteCarloInput is required.")
        if len(inputs) > MAX_MC_VARIABLES:
            raise ResourceLimitError(f"Input variable count exceeds {MAX_MC_VARIABLES}.")
        var_ids = [inp.variable_id for inp in inputs]
        if len(set(var_ids)) != len(var_ids):
            raise ContractError("Duplicate variable_id in MonteCarloInput sequence.")

        if model == MeasurementModelId.LINEAR_COMBINATION:
            if weights is None or len(weights) != len(inputs):
                raise ContractError("LINEAR_COMBINATION requires weights matching inputs length.")
            validated_weights: list[float] | None = [
                validate_finite_float(w, f"weights[{i}]") for i, w in enumerate(weights)
            ]
        else:
            validated_weights = None

        effective_corr = policy.correlation_model
        factor_mat: list[list[float]] | None = None
        means_vec: list[float] = []

        if covariance is not None:
            if set(covariance.variable_names) != set(var_ids):
                raise ContractError(
                    "CovarianceMatrix variable_names must match MonteCarloInput variable_ids."
                )
            if list(covariance.variable_names) != var_ids:
                raise ContractError(
                    "CovarianceMatrix variable_names must be in the same order as inputs."
                )
            if effective_corr == CorrelationModel.NONE:
                effective_corr = CorrelationModel.MULTIVARIATE_NORMAL

            if effective_corr == CorrelationModel.MULTIVARIATE_NORMAL:
                if any(inp.distribution != MCDistributionKind.NORMAL for inp in inputs):
                    raise UnsupportedVerificationError(
                        "MULTIVARIATE_NORMAL sampling is only supported for NORMAL distributions "
                        "(use correlation_model='gaussian_copula' for non-Gaussian marginals)."
                    )
                factor_mat = _cholesky_or_psd_factor(covariance)
                for inp in inputs:
                    assert inp.mean is not None
                    means_vec.append(inp.mean)
            else:
                # GAUSSIAN_COPULA
                corr_mat = _covariance_to_correlation(covariance)
                factor_mat = _cholesky_or_psd_factor(corr_mat)
        elif effective_corr != CorrelationModel.NONE:
            raise ContractError(
                f"correlation_model={effective_corr.value!r} requires a CovarianceMatrix."
            )

        emp_cache = {
            inp.variable_id: _build_empirical_cdf(inp)
            for inp in inputs
            if inp.distribution == MCDistributionKind.EMPIRICAL
        }

        rng = random.Random(policy.seed)
        unit_pts, rep_sizes = _generate_unit_samples(policy.num_samples, len(inputs), policy, rng)

        valid_vals: list[float] = []
        invalid_count = 0
        n_valid = 0
        mean = 0.0
        m2 = 0.0
        m3 = 0.0
        min_v = float("inf")
        max_v = float("-inf")

        dim = len(inputs)
        # Evaluate all samples and collect valid outputs
        rep_means: list[float] = []
        rep_cursor = 0
        rep_idx = 0
        rep_acc: list[float] = []

        batch_size_base, rem = divmod(policy.num_samples, policy.num_batches)
        batches: list[MonteCarloBatchDiagnostic] = []
        prev_running_mean: float | None = None

        sample_cursor = 0
        for b_idx in range(policy.num_batches):
            b_size = batch_size_base + (1 if b_idx < rem else 0)
            b_vals: list[float] = []
            for _ in range(b_size):
                u_vec = unit_pts[sample_cursor]
                sample_cursor += 1

                if factor_mat is not None:
                    z = [_norm_ppf(u) for u in u_vec]
                    y_corr = [
                        math.fsum(factor_mat[i][k] * z[k] for k in range(dim)) for i in range(dim)
                    ]
                    if effective_corr == CorrelationModel.MULTIVARIATE_NORMAL:
                        xs = [means_vec[i] + y_corr[i] for i in range(dim)]
                    else:
                        xs = [
                            _inverse_marginal(inputs[i], _norm_cdf(y_corr[i]), emp_cache)
                            for i in range(dim)
                        ]
                else:
                    xs = [_inverse_marginal(inputs[i], u_vec[i], emp_cache) for i in range(dim)]

                try:
                    y = _evaluate_model_sample(model, xs, validated_weights)
                except (ZeroDivisionError, ValueError, ArithmeticError) as exc:
                    if policy.failure_policy == MCFailurePolicy.REJECT_RUN:
                        raise ContractError(
                            f"Model evaluation failed during Monte Carlo sampling: {exc}"
                        ) from exc
                    invalid_count += 1
                    if rep_sizes is not None:
                        rep_cursor += 1
                        if rep_cursor >= rep_sizes[rep_idx]:
                            if rep_acc:
                                rep_means.append(math.fsum(rep_acc) / len(rep_acc))
                            rep_acc = []
                            rep_cursor = 0
                            rep_idx += 1
                    continue

                b_vals.append(y)
                valid_vals.append(y)
                if rep_sizes is not None:
                    rep_acc.append(y)
                    rep_cursor += 1
                    if rep_cursor >= rep_sizes[rep_idx]:
                        rep_means.append(math.fsum(rep_acc) / len(rep_acc))
                        rep_acc = []
                        rep_cursor = 0
                        rep_idx += 1

                n_valid += 1
                delta = y - mean
                delta_n = delta / n_valid
                term1 = delta * delta_n * (n_valid - 1)
                mean += delta_n
                m3 += term1 * delta_n * (n_valid - 2) - 3.0 * delta_n * m2
                m2 += term1
                min_v = min(min_v, y)
                max_v = max(max_v, y)

            if len(b_vals) >= 2:
                b_mean = math.fsum(b_vals) / len(b_vals)
                b_var = math.fsum((v - b_mean) ** 2 for v in b_vals) / (len(b_vals) - 1)
            elif len(b_vals) == 1:
                b_mean = b_vals[0]
                b_var = 0.0
            else:
                b_mean = float("nan")
                b_var = float("nan")

            run_std = math.sqrt(m2 / (n_valid - 1)) if n_valid >= 2 else 0.0
            run_mcse = (
                run_std / math.sqrt(n_valid)
                if (
                    n_valid >= 1
                    and policy.sampling_strategy
                    in (SamplingStrategy.PSEUDORANDOM, SamplingStrategy.LHS)
                )
                else 0.0
            )
            mean_change = abs(mean - prev_running_mean) if prev_running_mean is not None else None
            prev_running_mean = mean

            if math.isfinite(b_mean) and math.isfinite(b_var):
                batches.append(
                    MonteCarloBatchDiagnostic(
                        batch_index=b_idx,
                        batch_size=len(b_vals),
                        batch_mean=b_mean,
                        batch_variance=b_var,
                        running_mean=mean,
                        running_std=run_std,
                        running_mcse=run_mcse,
                        mean_change=mean_change,
                    )
                )

        if n_valid < 2:
            raise ContractError("Insufficient valid Monte Carlo samples (< 2) to estimate moments.")

        std = math.sqrt(m2 / (n_valid - 1))
        mcse: float | None
        if policy.sampling_strategy == SamplingStrategy.QMC_HALTON:
            mcse = None
        elif policy.sampling_strategy == SamplingStrategy.RQMC_HALTON:
            if len(rep_means) >= 2:
                rm_mean = math.fsum(rep_means) / len(rep_means)
                rm_var = math.fsum((m - rm_mean) ** 2 for m in rep_means) / (len(rep_means) - 1)
                mcse = math.sqrt(rm_var / len(rep_means))
            else:
                mcse = None
        else:
            mcse = std / math.sqrt(n_valid)

        skewness: float | None = None
        if m2 > 0.0 and n_valid >= 3:
            skewness = (math.sqrt(n_valid) * m3) / (m2**1.5)

        sorted_vals = sorted(valid_vals)
        q_map = {f"{q:g}": _empirical_quantile(sorted_vals, q) for q in policy.quantiles}

        conv_checks: list[bool] = []
        if policy.target_abs_mcse is not None:
            conv_checks.append(mcse is not None and mcse <= policy.target_abs_mcse)
        if policy.target_rel_mcse is not None:
            if mcse is not None and abs(mean) > 1e-15:
                conv_checks.append((mcse / abs(mean)) <= policy.target_rel_mcse)
            else:
                conv_checks.append(False)
        converged_mcse: bool | None = all(conv_checks) if conv_checks else None

        warnings: list[VerificationWarning] = []
        if invalid_count > 0:
            classification = ResultClassification.INCONCLUSIVE
            warnings.append(
                VerificationWarning(
                    code="EVVE_MC_DOMAIN_REJECTIONS",
                    message=(
                        f"{invalid_count} sample(s) failed model domain checks; rejection alters "
                        "the effective input distribution."
                    ),
                )
            )
        elif converged_mcse is False:
            classification = ResultClassification.INCONCLUSIVE
            warnings.append(
                VerificationWarning(
                    code="EVVE_MC_TARGET_MCSE_NOT_MET",
                    message="Monte Carlo standard error did not meet configured target_mcse.",
                )
            )
        else:
            classification = ResultClassification.PASS

        summary = MonteCarloSummary(
            sample_count=policy.num_samples,
            valid_count=n_valid,
            invalid_count=invalid_count,
            mean=mean,
            std=std,
            mcse=mcse,
            minimum=min_v,
            maximum=max_v,
            skewness=skewness,
            quantiles=q_map,
        )
        diagnostics = MonteCarloDiagnostics(
            batches=tuple(batches),
            converged_to_target_mcse=converged_mcse,
            prng_algorithm=PRNG_ALGORITHM,
            prng_version=PRNG_VERSION,
            quantile_method=QUANTILE_METHOD,
            sampling_strategy=policy.sampling_strategy.value,
            correlation_model=effective_corr.value,
            num_replicates=policy.num_replicates
            if policy.sampling_strategy == SamplingStrategy.RQMC_HALTON
            else None,
            rqmc_replicate_means=tuple(rep_means) if rep_means else None,
        )
        assumptions_list = [
            NumericalAssumption(
                assumption_id="mc_prng_scope",
                statement=(
                    f"Sampling strategy={policy.sampling_strategy.value} using {PRNG_ALGORITHM} "
                    f"(v{PRNG_VERSION}); cross-platform bitwise identity is not promised."
                ),
            ),
            NumericalAssumption(
                assumption_id="mc_quantiles_not_ci",
                statement=(
                    "Empirical central quantiles characterize output dispersion and are not "
                    "automatically a confidence interval for the mean."
                ),
            ),
        ]
        if effective_corr == CorrelationModel.GAUSSIAN_COPULA:
            assumptions_list.append(
                NumericalAssumption(
                    assumption_id="gaussian_copula_dependence",
                    statement=(
                        "Gaussian copula preserves declared marginal distributions and latent "
                        "Gaussian correlation structure; it does not model tail dependence."
                    ),
                )
            )

        payload = {
            "schema_version": EVIDENCE_SCHEMA_VERSION_V6,
            "run_id": run_id,
            "model_id": model.value,
            "seed": policy.seed,
            "classification": classification.value,
            "summary": summary.to_dict(),
            "diagnostics": diagnostics.to_dict(),
        }
        return MonteCarloResult(
            run_id=run_id,
            model_id=model.value,
            output_unit=output_unit,
            seed=policy.seed,
            classification=classification,
            summary=summary,
            diagnostics=diagnostics,
            retained_samples=tuple(valid_vals) if policy.retain_samples else (),
            assumptions=tuple(assumptions_list),
            warnings=tuple(warnings),
            evidence_digest=sha256_canonical(payload),
        )
    except UnsupportedVerificationError as exc:
        return MonteCarloResult(
            run_id=run_id,
            model_id=model_id.value if isinstance(model_id, MeasurementModelId) else str(model_id),
            output_unit=output_unit,
            seed=policy.seed,
            classification=ResultClassification.UNSUPPORTED,
            summary=None,
            diagnostics=None,
            error_code=exc.code,
            error_message=exc.message,
        )
    except EVVEError as exc:
        return MonteCarloResult(
            run_id=run_id,
            model_id=model_id.value if isinstance(model_id, MeasurementModelId) else str(model_id),
            output_unit=output_unit,
            seed=policy.seed,
            classification=ResultClassification.ERROR,
            summary=None,
            diagnostics=None,
            error_code=exc.code,
            error_message=exc.message,
        )


def analyze_monte_carlo_convergence(result: MonteCarloResult) -> dict[str, object]:
    """Summarize batch convergence diagnostics from a MonteCarloResult."""
    if result.summary is None or result.diagnostics is None:
        return {"status": result.classification.value, "batches": 0}
    batches = result.diagnostics.batches
    final_change = batches[-1].mean_change if batches else None
    return {
        "status": result.classification.value,
        "sampling_strategy": result.diagnostics.sampling_strategy,
        "valid_samples": result.summary.valid_count,
        "mcse": result.summary.mcse,
        "final_batch_mean_change": final_change,
        "converged_to_target_mcse": result.diagnostics.converged_to_target_mcse,
    }


def compare_uncertainty_methods(
    run_id: str,
    model_id: MeasurementModelId | str,
    inputs: Sequence[MonteCarloInput],
    policy: MonteCarloPolicy,
    *,
    covariance: CovarianceMatrix | None = None,
    weights: Sequence[float] | None = None,
    output_unit: str = "1",
    nonlinearity_rel_tol: float = 0.05,
) -> MethodComparisonResult:
    """Compare first-order Taylor propagation against deterministic Monte Carlo / QMC
    propagation.
    """
    means: list[float] = []
    stds: list[float] = []
    for inp in inputs:
        if inp.distribution == MCDistributionKind.NORMAL:
            assert inp.mean is not None and inp.std is not None
            means.append(inp.mean)
            stds.append(inp.std)
        elif inp.distribution == MCDistributionKind.UNIFORM:
            assert inp.low is not None and inp.high is not None
            means.append(0.5 * (inp.low + inp.high))
            stds.append((inp.high - inp.low) / (2.0 * math.sqrt(3.0)))
        elif inp.distribution == MCDistributionKind.TRIANGULAR:
            assert inp.center is not None and inp.half_width is not None
            means.append(inp.center)
            stds.append(inp.half_width / math.sqrt(6.0))
        else:
            vals, _ = _build_empirical_cdf(inp)
            probs = inp.empirical_probs or tuple(1.0 / len(vals) for _ in vals)
            mu = math.fsum(v * p for v, p in zip(vals, probs, strict=True))
            var = math.fsum(((v - mu) ** 2) * p for v, p in zip(vals, probs, strict=True))
            means.append(mu)
            stds.append(math.sqrt(var))

    fo = propagate_uncertainty(
        model_id,
        means,
        None if covariance is not None else stds,
        covariance=covariance,
        weights=weights,
        output_unit=output_unit,
    )
    mc = run_monte_carlo(
        run_id,
        model_id,
        inputs,
        policy,
        covariance=covariance,
        weights=weights,
        output_unit=output_unit,
    )
    if mc.summary is None:
        return MethodComparisonResult(
            model_id=fo.model_id,
            output_unit=output_unit,
            first_order_value=fo.output_value,
            first_order_uncertainty=fo.combined_standard_uncertainty,
            mc_mean=float("nan"),
            mc_std=float("nan"),
            mc_se=None,
            relative_std_diff=None,
            mean_shift=float("nan"),
            nonlinearity_warnings=mc.warnings,
            classification=mc.classification,
        )

    rel_diff: float | None = None
    if mc.summary.std > 0.0:
        rel_diff = abs(mc.summary.std - fo.combined_standard_uncertainty) / mc.summary.std
    mean_shift = mc.summary.mean - fo.output_value

    warnings = list(mc.warnings)
    if rel_diff is not None and rel_diff > nonlinearity_rel_tol:
        warnings.append(
            VerificationWarning(
                code="EVVE_NONLINEAR_UQ_DIVERGENCE",
                message=(
                    f"Monte Carlo std ({mc.summary.std:.6g}) differs from first-order Taylor "
                    f"uncertainty ({fo.combined_standard_uncertainty:.6g}) by {rel_diff:.2%}."
                ),
            )
        )
    if mc.summary.skewness is not None and abs(mc.summary.skewness) > 0.5:
        warnings.append(
            VerificationWarning(
                code="EVVE_SKEWED_OUTPUT_DISTRIBUTION",
                message=f"Output distribution shows notable skewness ({mc.summary.skewness:.3f}).",
            )
        )

    payload = {
        "schema_version": EVIDENCE_SCHEMA_VERSION_V6,
        "model_id": fo.model_id,
        "first_order_uncertainty": fo.combined_standard_uncertainty,
        "mc_std": mc.summary.std,
        "mc_mean": mc.summary.mean,
    }
    return MethodComparisonResult(
        model_id=fo.model_id,
        output_unit=output_unit,
        first_order_value=fo.output_value,
        first_order_uncertainty=fo.combined_standard_uncertainty,
        mc_mean=mc.summary.mean,
        mc_std=mc.summary.std,
        mc_se=mc.summary.mcse,
        relative_std_diff=rel_diff,
        mean_shift=mean_shift,
        nonlinearity_warnings=tuple(warnings),
        classification=mc.classification,
        evidence_digest=sha256_canonical(payload),
    )
