"""Iterative residual diagnostics and convergence tests for EVVE v0.2.0."""

from __future__ import annotations

import pytest

from evve import (
    ConvergencePolicy,
    ConvergenceStatus,
    ResidualHistory,
    ResidualNormalization,
    ResidualSeries,
    ResultClassification,
    analyze_residual_history,
)
from evve.exceptions import ContractError


def test_convergent_exponential_decay_and_metrics() -> None:
    vals = [1.0, 0.1, 0.01, 0.001, 0.0001]
    hist = ResidualHistory(
        history_id="conv-1",
        iterations=(0, 1, 2, 3, 4),
        series=(ResidualSeries(series_id="l2", values=tuple(vals), residual_definition="L2"),),
    )
    policy = ConvergencePolicy(
        absolute_threshold=1e-4,
        relative_reduction_threshold=1e-3,
        window_size=4,
    )
    res = analyze_residual_history(hist, policy)
    assert res.global_status == ConvergenceStatus.CONVERGED
    assert res.verification_classification == ResultClassification.PASS
    m = res.diagnostics[0].metrics
    assert m.initial_residual == 1.0
    assert m.final_residual == 1e-4
    assert m.log10_reduction == pytest.approx(4.0, abs=1e-12)
    assert m.geometric_mean_reduction_factor == pytest.approx(0.1, rel=1e-12)


def test_stagnation_oscillation_divergence_detection() -> None:
    # Stagnating
    h_stag = ResidualHistory(
        history_id="stag-1",
        iterations=(0, 1, 2, 3, 4, 5),
        series=(
            ResidualSeries(
                series_id="r",
                values=(1.0, 0.5, 0.5, 0.5, 0.5, 0.5),
                residual_definition="L2",
            ),
        ),
    )
    r_stag = analyze_residual_history(
        h_stag, ConvergencePolicy(absolute_threshold=1e-6, window_size=4, stagnation_slope_tol=1e-4)
    )
    assert r_stag.global_status == ConvergenceStatus.STAGNATING
    assert r_stag.verification_classification == ResultClassification.FAIL

    # Diverging
    h_div = ResidualHistory(
        history_id="div-1",
        iterations=(0, 1, 2, 3, 4),
        series=(
            ResidualSeries(
                series_id="r",
                values=(0.1, 0.2, 0.4, 0.8, 1.6),
                residual_definition="L2",
            ),
        ),
    )
    r_div = analyze_residual_history(
        h_div, ConvergencePolicy(absolute_threshold=1e-4, window_size=4, divergence_slope_tol=0.01)
    )
    assert r_div.global_status == ConvergenceStatus.DIVERGING
    assert r_div.verification_classification == ResultClassification.FAIL

    # Signed oscillation
    h_osc = ResidualHistory(
        history_id="osc-1",
        iterations=(0, 1, 2, 3, 4, 5),
        series=(
            ResidualSeries(
                series_id="r",
                values=(0.5, -0.4, 0.35, -0.3, 0.25, -0.2),
                residual_definition="signed",
                signed=True,
            ),
        ),
    )
    r_osc = analyze_residual_history(
        h_osc,
        ConvergencePolicy(absolute_threshold=1e-3, window_size=4, oscillation_sign_changes_min=3),
    )
    assert r_osc.global_status == ConvergenceStatus.OSCILLATING
    assert r_osc.verification_classification == ResultClassification.FAIL


def test_zero_residual_and_inconclusive_no_thresholds() -> None:
    hist = ResidualHistory(
        history_id="zero-1",
        iterations=(0, 1, 2),
        series=(ResidualSeries(series_id="r", values=(1.0, 0.1, 0.0), residual_definition="L2"),),
    )
    res = analyze_residual_history(hist, ConvergencePolicy(window_size=2))
    assert res.global_status == ConvergenceStatus.INCONCLUSIVE
    assert res.verification_classification == ResultClassification.INCONCLUSIVE
    assert res.diagnostics[0].metrics.zero_residual_count == 1
    assert res.diagnostics[0].metrics.log10_reduction is None


def test_multi_series_aggregation_and_metamorphic_scaling() -> None:
    s1 = ResidualSeries(series_id="a", values=(1.0, 0.1, 0.01, 0.001), residual_definition="L2")
    s2 = ResidualSeries(series_id="b", values=(1.0, 0.5, 0.25, 0.125), residual_definition="L2")
    hist = ResidualHistory(history_id="multi", iterations=(0, 1, 2, 3), series=(s1, s2))
    res = analyze_residual_history(hist, ConvergencePolicy(absolute_threshold=1e-2, window_size=3))
    assert res.global_status == ConvergenceStatus.NOT_CONVERGED
    assert res.verification_classification == ResultClassification.FAIL

    # Metamorphic: scaling positive residuals by constant preserves log10_reduction
    k = 7.5
    hist_scaled = ResidualHistory(
        history_id="scaled",
        iterations=(0, 1, 2, 3),
        series=(
            ResidualSeries(
                series_id="a", values=tuple(v * k for v in s1.values), residual_definition="L2"
            ),
        ),
    )
    r_orig = analyze_residual_history(hist, ConvergencePolicy(window_size=3)).diagnostics[0].metrics
    r_scal = (
        analyze_residual_history(hist_scaled, ConvergencePolicy(window_size=3))
        .diagnostics[0]
        .metrics
    )
    assert r_orig.log10_reduction == pytest.approx(r_scal.log10_reduction, rel=1e-12)


def test_residual_contract_rejections() -> None:
    with pytest.raises(ContractError, match="strictly increasing"):
        ResidualHistory(
            history_id="bad-iter",
            iterations=(0, 2, 2),
            series=(
                ResidualSeries(series_id="r", values=(1.0, 0.5, 0.1), residual_definition="L2"),
            ),
        )
    with pytest.raises(ContractError, match="negative values"):
        ResidualSeries(series_id="neg", values=(1.0, -0.1), residual_definition="L2", signed=False)

    # Cannot normalize by zero initial residual
    hist_zero_init = ResidualHistory(
        history_id="z0",
        iterations=(0, 1),
        series=(ResidualSeries(series_id="r", values=(0.0, 0.0), residual_definition="L2"),),
    )
    with pytest.raises(ContractError, match="zero initial residual"):
        analyze_residual_history(
            hist_zero_init, ConvergencePolicy(normalization=ResidualNormalization.INITIAL)
        )


def test_threshold_crossing_with_oscillation_or_deterioration() -> None:
    # Crosses threshold but oscillates persistently
    h_osc_ok = ResidualHistory(
        history_id="osc-thr",
        iterations=(0, 1, 2, 3, 4, 5),
        series=(
            ResidualSeries(
                series_id="r",
                values=(1.0, 1e-4, -9e-5, 8e-5, -7e-5, 6e-5),
                residual_definition="signed",
                signed=True,
            ),
        ),
    )
    res_warn = analyze_residual_history(
        h_osc_ok,
        ConvergencePolicy(
            absolute_threshold=1e-3,
            window_size=4,
            oscillation_sign_changes_min=3,
            require_stable_convergence=False,
        ),
    )
    assert res_warn.global_status == ConvergenceStatus.CONVERGED
    assert any(w.code == "EVVE_CONVERGED_WITH_OSCILLATION" for w in res_warn.warnings)

    res_strict = analyze_residual_history(
        h_osc_ok,
        ConvergencePolicy(
            absolute_threshold=1e-3,
            window_size=4,
            oscillation_sign_changes_min=3,
            require_stable_convergence=True,
        ),
    )
    assert res_strict.global_status == ConvergenceStatus.OSCILLATING
    assert res_strict.verification_classification == ResultClassification.FAIL

    # Crosses threshold early, then deteriorates/diverges
    h_det = ResidualHistory(
        history_id="det-thr",
        iterations=(0, 1, 2, 3, 4, 5, 6),
        series=(
            ResidualSeries(
                series_id="r",
                values=(1.0, 1e-5, 2e-5, 5e-5, 2e-4, 8e-4, 3.2e-3),
                residual_definition="L2",
            ),
        ),
    )
    res_det = analyze_residual_history(
        h_det,
        ConvergencePolicy(absolute_threshold=1e-2, window_size=4, divergence_slope_tol=0.05),
    )
    assert res_det.global_status == ConvergenceStatus.DIVERGING
    assert res_det.verification_classification == ResultClassification.FAIL
