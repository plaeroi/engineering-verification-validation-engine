"""Deterministic iterative residual-history analysis for EVVE v0.2.0."""

from __future__ import annotations

import math

from evve.contracts.convergence import (
    ConvergenceDiagnostic,
    ConvergencePolicy,
    ConvergenceResult,
    ConvergenceStatus,
    NumericalAssumption,
    ResidualHistory,
    ResidualMetrics,
    ResidualNormalization,
    ResidualSeries,
    VerificationWarning,
)
from evve.contracts.results import ResultClassification
from evve.evidence.hashing import sha256_canonical
from evve.exceptions import ContractError


def _normalize_magnitudes(
    series: ResidualSeries,
    history: ResidualHistory,
    policy: ConvergencePolicy,
) -> tuple[tuple[float, ...], float]:
    """Return non-negative residual magnitudes and applied scale factor."""
    if (
        history.normalization != ResidualNormalization.NONE
        and policy.normalization != ResidualNormalization.NONE
        and history.normalization != policy.normalization
    ):
        raise ContractError(
            f"Conflicting normalization policies: history={history.normalization.value}, "
            f"policy={policy.normalization.value}."
        )

    mags = tuple(abs(v) for v in series.values)
    if policy.normalization == ResidualNormalization.NONE:
        return mags, 1.0
    if policy.normalization == ResidualNormalization.INITIAL:
        r0 = mags[0]
        if r0 == 0.0:
            raise ContractError(
                f"Cannot normalize series '{series.series_id}' by zero initial residual."
            )
        return tuple(m / r0 for m in mags), r0
    # SCALE
    assert policy.normalization_scale is not None
    scale = policy.normalization_scale
    return tuple(m / scale for m in mags), scale


def _ols_slope(xs: list[float], ys: list[float]) -> float | None:
    """Compute ordinary least-squares slope dy/dx; returns None if degenerate."""
    n = len(xs)
    if n < 2:
        return None
    mean_x = math.fsum(xs) / n
    mean_y = math.fsum(ys) / n
    sxx = math.fsum((x - mean_x) ** 2 for x in xs)
    if sxx == 0.0:
        return None
    sxy = math.fsum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    return sxy / sxx


def _sample_std(vals: list[float]) -> float | None:
    n = len(vals)
    if n < 2:
        return None
    mean_v = math.fsum(vals) / n
    var = math.fsum((v - mean_v) ** 2 for v in vals) / (n - 1)
    return math.sqrt(var)


def _compute_series_metrics(
    series_id: str,
    iterations: tuple[int, ...],
    mags: tuple[float, ...],
    policy: ConvergencePolicy,
) -> ResidualMetrics:
    n = len(mags)
    r_init = mags[0]
    r_final = mags[-1]
    r_min = min(mags)
    r_max = max(mags)
    abs_red = r_init - r_final
    zero_count = sum(1 for m in mags if m == 0.0)

    reduction_ratio: float | None = None
    log10_red: float | None = None
    geom_factor: float | None = None

    if r_init > 0.0:
        if r_final == 0.0:
            reduction_ratio = 0.0
        else:
            log_diff = math.log(r_final) - math.log(r_init)
            try:
                reduction_ratio = math.exp(log_diff)
            except OverflowError:
                reduction_ratio = None
            log10_red = math.log10(r_init) - math.log10(r_final)
            span = iterations[-1] - iterations[0]
            if span > 0:
                try:
                    geom_factor = 10.0 ** (-log10_red / span)
                except OverflowError:
                    geom_factor = None

    win = min(n, policy.window_size)
    win_iters = [float(it) for it in iterations[-win:]]
    win_mags = list(mags[-win:])

    recent_slope: float | None = None
    recent_var: float | None = None
    if win >= 2:
        if all(m > 0.0 for m in win_mags):
            log_win = [math.log10(m) for m in win_mags]
            recent_slope = _ols_slope(win_iters, log_win)
            recent_var = _sample_std(log_win)
        else:
            recent_var = _sample_std(win_mags)

    crossings = 0
    if policy.absolute_threshold is not None and n >= 2:
        thr = policy.absolute_threshold
        for i in range(1, n):
            prev_ok = mags[i - 1] <= thr
            curr_ok = mags[i] <= thr
            if prev_ok != curr_ok:
                crossings += 1

    return ResidualMetrics(
        series_id=series_id,
        sample_count=n,
        initial_residual=r_init,
        final_residual=r_final,
        min_residual=r_min,
        max_residual=r_max,
        absolute_reduction=abs_red,
        reduction_ratio=reduction_ratio,
        log10_reduction=log10_red,
        geometric_mean_reduction_factor=geom_factor,
        recent_window_slope=recent_slope,
        recent_window_variability=recent_var,
        threshold_crossings=crossings,
        zero_residual_count=zero_count,
    )


def _count_sign_and_direction_reversals(
    raw_values: tuple[float, ...],
    mags: tuple[float, ...],
    *,
    signed: bool,
    window: int,
) -> tuple[int, int]:
    """Return (signed_reversals, magnitude_direction_reversals) in recent window."""
    raw_win = raw_values[-window:]
    mag_win = mags[-window:]

    signed_rev = 0
    if signed and len(raw_win) >= 2:
        prev_sign = 0
        for v in raw_win:
            sgn = 1 if v > 0.0 else (-1 if v < 0.0 else 0)
            if sgn != 0:
                if prev_sign != 0 and sgn != prev_sign:
                    signed_rev += 1
                prev_sign = sgn

    mag_rev = 0
    if len(mag_win) >= 3:
        prev_dir = 0
        for i in range(1, len(mag_win)):
            diff = mag_win[i] - mag_win[i - 1]
            d = 1 if diff > 0.0 else (-1 if diff < 0.0 else 0)
            if d != 0:
                if prev_dir != 0 and d != prev_dir:
                    mag_rev += 1
                prev_dir = d

    return signed_rev, mag_rev


def analyze_residual_history(
    history: ResidualHistory,
    policy: ConvergencePolicy,
) -> ConvergenceResult:
    """Analyze iterative residual history deterministically under a ConvergencePolicy."""
    diagnostics: list[ConvergenceDiagnostic] = []
    warnings: list[VerificationWarning] = []

    qoi_ok: bool | None = None
    if policy.qoi_stability_tol is not None:
        if history.qoi_history is None:
            warnings.append(
                VerificationWarning(
                    code="EVVE_QOI_HISTORY_MISSING",
                    message=(
                        "qoi_stability_tol was specified, but ResidualHistory.qoi_history "
                        "is not provided."
                    ),
                )
            )
            qoi_ok = False
        else:
            win = min(len(history.qoi_history), policy.window_size)
            q_win = history.qoi_history[-win:]
            qoi_ok = (max(q_win) - min(q_win)) <= policy.qoi_stability_tol

    for series in history.series:
        mags, _ = _normalize_magnitudes(series, history, policy)
        metrics = _compute_series_metrics(series.series_id, history.iterations, mags, policy)
        notes: list[str] = []

        if metrics.zero_residual_count > 0:
            notes.append(
                f"Series contains {metrics.zero_residual_count} zero residual entry/entries; "
                "logarithmic reduction metrics are omitted at zero entries."
            )

        # Threshold evaluation
        checks: list[bool] = []
        if policy.absolute_threshold is not None:
            checks.append(metrics.final_residual <= policy.absolute_threshold)
        if policy.relative_reduction_threshold is not None:
            if metrics.reduction_ratio is None:
                checks.append(False)
                notes.append("Relative reduction ratio is undefined (zero initial residual).")
            else:
                checks.append(metrics.reduction_ratio <= policy.relative_reduction_threshold)
        if qoi_ok is not None:
            checks.append(qoi_ok)

        threshold_satisfied: bool | None = all(checks) if checks else None

        if policy.max_iterations is not None and history.iterations[-1] > policy.max_iterations:
            notes.append(
                f"Final iteration {history.iterations[-1]} "
                f"exceeds max_iterations={policy.max_iterations}."
            )
            if threshold_satisfied is True:
                threshold_satisfied = False

        has_window = len(mags) >= policy.window_size
        diverging = bool(
            has_window
            and metrics.recent_window_slope is not None
            and metrics.recent_window_slope >= policy.divergence_slope_tol
        )

        signed_rev, mag_rev = _count_sign_and_direction_reversals(
            series.values,
            mags,
            signed=series.signed,
            window=min(len(mags), policy.window_size + 2),
        )
        oscillating = False
        if series.signed and signed_rev >= policy.oscillation_sign_changes_min:
            oscillating = True
            notes.append(f"Detected {signed_rev} signed residual reversals in recent window.")
        elif (
            mag_rev >= policy.oscillation_sign_changes_min
            and metrics.recent_window_variability is not None
            and metrics.recent_window_variability > 1e-12
        ):
            oscillating = True
            notes.append(
                f"Detected {mag_rev} non-trivial residual magnitude reversals in recent window."
            )

        stagnating = bool(
            has_window
            and not diverging
            and not oscillating
            and threshold_satisfied is not True
            and metrics.recent_window_slope is not None
            and abs(metrics.recent_window_slope) <= policy.stagnation_slope_tol
        )
        if stagnating:
            notes.append(
                f"Recent-window log10 slope ({metrics.recent_window_slope:.3e}) is within "
                f"stagnation tolerance ({policy.stagnation_slope_tol:.3e})."
            )

        if diverging:
            status = ConvergenceStatus.DIVERGING
        elif threshold_satisfied is True:
            if oscillating:
                warnings.append(
                    VerificationWarning(
                        code="EVVE_CONVERGED_WITH_OSCILLATION",
                        message=(
                            f"Series '{series.series_id}' met threshold criteria while "
                            "exhibiting persistent oscillation in the recent window."
                        ),
                    )
                )
                status = (
                    ConvergenceStatus.OSCILLATING
                    if policy.require_stable_convergence
                    else ConvergenceStatus.CONVERGED
                )
            elif stagnating:
                warnings.append(
                    VerificationWarning(
                        code="EVVE_CONVERGED_WITH_STAGNATION",
                        message=(
                            f"Series '{series.series_id}' met threshold criteria while "
                            "stagnating in the recent window."
                        ),
                    )
                )
                status = ConvergenceStatus.CONVERGED
            else:
                status = ConvergenceStatus.CONVERGED
        elif oscillating:
            status = ConvergenceStatus.OSCILLATING
        elif stagnating:
            status = ConvergenceStatus.STAGNATING
        elif threshold_satisfied is False:
            status = ConvergenceStatus.NOT_CONVERGED
        else:
            status = ConvergenceStatus.INCONCLUSIVE
            notes.append("No residual convergence thresholds configured; status is inconclusive.")

        diagnostics.append(
            ConvergenceDiagnostic(
                series_id=series.series_id,
                status=status,
                metrics=metrics,
                threshold_satisfied=threshold_satisfied,
                stagnating=stagnating,
                oscillating=oscillating,
                diverging=diverging,
                notes=tuple(notes),
            )
        )

    # Aggregate required series
    req_diags = [d for d, s in zip(diagnostics, history.series, strict=True) if s.required]
    if not req_diags:
        req_diags = diagnostics

    statuses = {d.status for d in req_diags}
    if ConvergenceStatus.DIVERGING in statuses:
        global_status = ConvergenceStatus.DIVERGING
        classification = ResultClassification.FAIL
    elif ConvergenceStatus.OSCILLATING in statuses:
        global_status = ConvergenceStatus.OSCILLATING
        classification = ResultClassification.FAIL
    elif ConvergenceStatus.STAGNATING in statuses:
        global_status = ConvergenceStatus.STAGNATING
        classification = ResultClassification.FAIL
    elif ConvergenceStatus.NOT_CONVERGED in statuses:
        global_status = ConvergenceStatus.NOT_CONVERGED
        classification = ResultClassification.FAIL
    elif ConvergenceStatus.INCONCLUSIVE in statuses:
        global_status = ConvergenceStatus.INCONCLUSIVE
        classification = ResultClassification.INCONCLUSIVE
    else:
        global_status = ConvergenceStatus.CONVERGED
        classification = ResultClassification.PASS

    assumptions = (
        NumericalAssumption(
            assumption_id="iterative_vs_discretization",
            statement=(
                "Iterative residual convergence evaluates discrete algebraic solver progress "
                "only; it does not establish grid independence or physical validation."
            ),
            category="methodology",
        ),
        NumericalAssumption(
            assumption_id="diagnostic_thresholds",
            statement=(
                "Stagnation, oscillation, and divergence indicators depend on user-configured "
                "window and slope parameters rather than universal physical laws."
            ),
            category="diagnostic",
        ),
    )

    payload_for_hash = {
        "history_id": history.history_id,
        "global_status": global_status.value,
        "classification": classification.value,
        "diagnostics": [d.to_dict() for d in diagnostics],
    }
    digest = sha256_canonical(payload_for_hash)

    return ConvergenceResult(
        history_id=history.history_id,
        global_status=global_status,
        verification_classification=classification,
        aggregation_rule="all_required_series_must_converge",
        diagnostics=tuple(diagnostics),
        assumptions=assumptions,
        warnings=tuple(warnings),
        evidence_digest=digest,
    )
