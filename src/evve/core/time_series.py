"""Correlated time-series autocorrelation, effective sample size, and stationarity diagnostics."""

from __future__ import annotations

import math

from evve.contracts.convergence import NumericalAssumption, VerificationWarning
from evve.contracts.evidence import EVIDENCE_SCHEMA_VERSION_V5
from evve.contracts.results import ResultClassification
from evve.contracts.time_series import (
    MAX_ACF_LAGS,
    AutocorrelationEntry,
    AutocorrelationResult,
    EffectiveSampleSizeResult,
    ESSMethod,
    StationarityDiagnostic,
    TimeSeriesObservation,
    TimeSeriesUncertaintyPolicy,
    TimeSeriesUncertaintyResult,
)
from evve.evidence.hashing import sha256_canonical
from evve.exceptions import EVVEError, UnsupportedVerificationError

ACF_ESTIMATOR = "biased_sample_acf_denom_n"
TRUNCATION_RULE = "initial_positive_sequence"


def _check_stationarity(
    vals: tuple[float, ...],
    policy: TimeSeriesUncertaintyPolicy,
) -> StationarityDiagnostic:
    n = len(vals)
    mid = n // 2
    h1 = vals[:mid]
    h2 = vals[mid:]

    m1 = math.fsum(h1) / len(h1)
    m2 = math.fsum(h2) / len(h2)
    v1 = math.fsum((x - m1) ** 2 for x in h1) / max(1, len(h1) - 1)
    v2 = math.fsum((x - m2) ** 2 for x in h2) / max(1, len(h2) - 1)

    pooled_std = math.sqrt(0.5 * (v1 + v2))
    mean_drift_ratio = (
        (abs(m2 - m1) / pooled_std) if pooled_std > 0.0 else (0.0 if m2 == m1 else float("inf"))
    )

    min_v = min(v1, v2)
    max_v = max(v1, v2)
    variance_ratio = (max_v / min_v) if min_v > 0.0 else (1.0 if max_v == 0.0 else None)

    warnings: list[VerificationWarning] = []
    plausible = True
    if not math.isfinite(mean_drift_ratio) or mean_drift_ratio > policy.mean_drift_ratio_tol:
        plausible = False
        warnings.append(
            VerificationWarning(
                code="EVVE_TIMESERIES_MEAN_DRIFT",
                message=(
                    f"Time series exhibits mean drift across halves "
                    f"(|m2 - m1| / pooled_std = {mean_drift_ratio:.3g} "
                    f"> {policy.mean_drift_ratio_tol})."
                ),
            )
        )
    if variance_ratio is not None and variance_ratio > policy.variance_ratio_tol:
        plausible = False
        warnings.append(
            VerificationWarning(
                code="EVVE_TIMESERIES_VARIANCE_DRIFT",
                message=(
                    f"Time series exhibits variance ratio {variance_ratio:.3g} > "
                    f"{policy.variance_ratio_tol} across halves."
                ),
            )
        )

    return StationarityDiagnostic(
        stationary_plausible=plausible,
        first_half_mean=m1,
        second_half_mean=m2,
        first_half_var=v1,
        second_half_var=v2,
        mean_drift_ratio=mean_drift_ratio if math.isfinite(mean_drift_ratio) else None,
        variance_ratio=variance_ratio,
        warnings=tuple(warnings),
    )


def estimate_effective_sample_size(
    values: tuple[float, ...],
    *,
    max_lag: int | None = None,
    ess_method: ESSMethod | str = ESSMethod.INITIAL_POSITIVE_SEQUENCE,
) -> tuple[AutocorrelationResult, EffectiveSampleSizeResult]:
    """Compute sample ACF and effective sample size under a documented truncation/taper rule."""
    method = ess_method if isinstance(ess_method, ESSMethod) else ESSMethod(ess_method)
    n = len(values)
    mean = math.fsum(values) / n
    centered = [v - mean for v in values]
    c0 = math.fsum(c * c for c in centered) / n

    lag_cap = max_lag if max_lag is not None else min(MAX_ACF_LAGS, max(1, n // 4))
    lag_cap = min(lag_cap, n - 1)

    entries: list[AutocorrelationEntry] = []
    if c0 == 0.0:
        for k in range(1, lag_cap + 1):
            entries.append(AutocorrelationEntry(lag=k, rho=0.0, pair_count=n - k))
        acf = AutocorrelationResult(
            estimator=ACF_ESTIMATOR,
            max_lag_evaluated=lag_cap,
            entries=tuple(entries),
        )
        ess = EffectiveSampleSizeResult(
            sample_count=n,
            effective_sample_size=float(n),
            truncation_lag=0,
            truncation_rule=method.value,
            autocorrelation_sum=0.0,
        )
        return acf, ess

    rhos: list[float] = []
    for k in range(1, lag_cap + 1):
        ck = math.fsum(centered[t] * centered[t + k] for t in range(n - k)) / n
        rho_k = ck / c0
        rhos.append(rho_k)
        entries.append(AutocorrelationEntry(lag=k, rho=rho_k, pair_count=n - k))

    rho_sum = 0.0
    trunc_lag = 0
    if method == ESSMethod.INITIAL_POSITIVE_SEQUENCE:
        for k, rho_k in enumerate(rhos, start=1):
            if rho_k <= 0.0:
                break
            rho_sum += rho_k
            trunc_lag = k
        denom = max(1.0 + 2.0 * rho_sum, 1.0)
        n_eff = max(1.0, min(float(n), n / denom))
    elif method == ESSMethod.GEYER_PAIRED_POSITIVE:
        for m in range(len(rhos) // 2):
            pair_sum = rhos[2 * m] + rhos[2 * m + 1]
            if pair_sum <= 0.0:
                break
            rho_sum += pair_sum
            trunc_lag = 2 * m + 2
        denom = max(1.0 + 2.0 * rho_sum, 1.0)
        n_eff = max(1.0, min(float(n), n / denom))
    else:
        # BARTLETT_TAPER: w_k = 1 - k / (lag_cap + 1), guarantees PSD spectral density
        rho_sum = math.fsum(
            (1.0 - k / (lag_cap + 1.0)) * rho_k for k, rho_k in enumerate(rhos, start=1)
        )
        trunc_lag = lag_cap
        denom = max(1.0 + 2.0 * rho_sum, 0.5)
        n_eff = max(1.0, min(2.0 * float(n), n / denom))

    acf = AutocorrelationResult(
        estimator=ACF_ESTIMATOR,
        max_lag_evaluated=lag_cap,
        entries=tuple(entries),
    )
    ess = EffectiveSampleSizeResult(
        sample_count=n,
        effective_sample_size=n_eff,
        truncation_lag=trunc_lag,
        truncation_rule=method.value,
        autocorrelation_sum=rho_sum,
    )
    return acf, ess


def analyze_time_series_uncertainty(
    observation: TimeSeriesObservation,
    policy: TimeSeriesUncertaintyPolicy | None = None,
) -> TimeSeriesUncertaintyResult:
    """Analyze stationary correlated time-series Type A uncertainty."""
    pol = policy or TimeSeriesUncertaintyPolicy()
    vals = observation.values
    n = len(vals)

    try:
        if observation.timestamps is not None and n >= 3:
            dts = [observation.timestamps[i] - observation.timestamps[i - 1] for i in range(1, n)]
            mean_dt = math.fsum(dts) / len(dts)
            if any(abs(dt - mean_dt) > pol.regularity_rel_tol * mean_dt for dt in dts):
                raise UnsupportedVerificationError(
                    "Irregularly sampled timestamps are not supported by equally spaced ACF."
                )

        mean = math.fsum(vals) / n
        sample_std = math.sqrt(math.fsum((v - mean) ** 2 for v in vals) / max(1, n - 1))

        if n < pol.min_samples:
            msg = (
                f"Time series '{observation.series_id}' has {n} samples; "
                f"at least {pol.min_samples} required for reliable ACF/n_eff estimation."
            )
            payload = {
                "schema_version": EVIDENCE_SCHEMA_VERSION_V5,
                "series_id": observation.series_id,
                "classification": ResultClassification.INCONCLUSIVE.value,
                "sample_count": n,
            }
            return TimeSeriesUncertaintyResult(
                series_id=observation.series_id,
                unit=observation.unit,
                sample_count=n,
                mean=mean,
                sample_std=sample_std,
                standard_uncertainty_mean=None,
                classification=ResultClassification.INCONCLUSIVE,
                autocorrelation=None,
                effective_sample_size=None,
                stationarity=None,
                warnings=(VerificationWarning(code="EVVE_INSUFFICIENT_TIMESERIES", message=msg),),
                evidence_digest=sha256_canonical(payload),
            )

        stationarity = _check_stationarity(vals, pol)
        acf, ess = estimate_effective_sample_size(
            vals, max_lag=pol.max_lag, ess_method=pol.ess_method
        )
        warnings = list(stationarity.warnings)

        if acf.entries and acf.entries[0].rho < 0.0 and pol.ess_method != ESSMethod.BARTLETT_TAPER:
            warnings.append(
                VerificationWarning(
                    code="EVVE_NEGATIVE_AUTOCORRELATION_CONSERVATIVE",
                    message=(
                        f"Negative lag-1 autocorrelation (rho_1={acf.entries[0].rho:.3f}) "
                        f"conservatively truncated under '{pol.ess_method.value}' (n_eff <= n)."
                    ),
                )
            )
        if ess.effective_sample_size > float(n):
            warnings.append(
                VerificationWarning(
                    code="EVVE_ESS_EXCEEDS_N_NEGATIVE_ACF",
                    message=(
                        f"Effective sample size ({ess.effective_sample_size:.2f}) exceeds n ({n}) "
                        "due to negative autocorrelation under Bartlett taper."
                    ),
                )
            )

        if sample_std == 0.0:
            warnings.append(
                VerificationWarning(
                    code="EVVE_CONSTANT_TIMESERIES",
                    message="Time series has zero variance; standard uncertainty of mean is 0.0.",
                )
            )

        if not stationarity.stationary_plausible and pol.fail_on_nonstationary:
            classification = ResultClassification.INCONCLUSIVE
            u_mean: float | None = None
        else:
            classification = ResultClassification.PASS
            u_mean = sample_std / math.sqrt(ess.effective_sample_size)

        assumptions = (
            NumericalAssumption(
                assumption_id="weak_stationarity",
                statement=(
                    "n_eff ≈ n / (1 + 2 * sum(rho_k)) assumes weak stationarity and regular "
                    "sampling; half-series drift checks are "
                    "heuristic diagnostics, not formal proofs."
                ),
            ),
        )
        payload = {
            "schema_version": EVIDENCE_SCHEMA_VERSION_V5,
            "series_id": observation.series_id,
            "classification": classification.value,
            "sample_count": n,
            "mean": mean,
            "sample_std": sample_std,
            "u_mean": u_mean,
            "ess": ess.to_dict(),
        }
        return TimeSeriesUncertaintyResult(
            series_id=observation.series_id,
            unit=observation.unit,
            sample_count=n,
            mean=mean,
            sample_std=sample_std,
            standard_uncertainty_mean=u_mean,
            classification=classification,
            autocorrelation=acf,
            effective_sample_size=ess,
            stationarity=stationarity,
            assumptions=assumptions,
            warnings=tuple(warnings),
            evidence_digest=sha256_canonical(payload),
        )
    except UnsupportedVerificationError as exc:
        return TimeSeriesUncertaintyResult(
            series_id=observation.series_id,
            unit=observation.unit,
            sample_count=n,
            mean=0.0,
            sample_std=0.0,
            standard_uncertainty_mean=None,
            classification=ResultClassification.UNSUPPORTED,
            autocorrelation=None,
            effective_sample_size=None,
            stationarity=None,
            error_code=exc.code,
            error_message=exc.message,
        )
    except EVVEError as exc:
        return TimeSeriesUncertaintyResult(
            series_id=observation.series_id,
            unit=observation.unit,
            sample_count=n,
            mean=0.0,
            sample_std=0.0,
            standard_uncertainty_mean=None,
            classification=ResultClassification.ERROR,
            autocorrelation=None,
            effective_sample_size=None,
            stationarity=None,
            error_code=exc.code,
            error_message=exc.message,
        )
