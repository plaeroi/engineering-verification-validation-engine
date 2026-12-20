"""Unequal-ratio grid convergence, time-series uncertainty, and Phase 5 CLI tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evve import (
    ConvergencePattern,
    MeshResolution,
    QuantityOfInterest,
    RefinementLevel,
    RefinementStudy,
    ResultClassification,
    TimeSeriesObservation,
    TimeSeriesUncertaintyPolicy,
    analyze_time_series_uncertainty,
    estimate_unequal_ratio_order,
    verify_refinement_study,
)
from evve.cli import EXIT_SUCCESS, main
from evve.exceptions import ContractError
from evve.io.phase5_io import load_monte_carlo_input


def test_gate_d29_unequal_ratio_manufactured_exact() -> None:
    """f(h) = 2 + 3*h^2 at h=[0.1, 0.25, 0.5] -> f=[2.03, 2.1875, 2.75], p=2, f_ext=2."""
    obs = estimate_unequal_ratio_order(2.03, 2.1875, 2.75, 0.1, 0.25, 0.5)
    assert obs.pattern == ConvergencePattern.MONOTONIC
    assert obs.observed_order == pytest.approx(2.0, abs=1e-10)

    levels = tuple(
        RefinementLevel(
            level_id=f"l{i}",
            mesh=MeshResolution(mesh_id=f"m{i}", dimension=2, spacing=h),
            qoi=QuantityOfInterest(name="q", value=v, unit="1", definition="manufactured"),
        )
        for i, (h, v) in enumerate(zip((0.1, 0.25, 0.5), (2.03, 2.1875, 2.75), strict=True))
    )
    study = RefinementStudy(study_id="unequal-ok", levels=levels, allow_unequal_ratios=True)
    report = verify_refinement_study(study)
    assert report.classification == ResultClassification.PASS
    assert report.observed_order is not None
    assert report.observed_order.observed_order == pytest.approx(2.0, abs=1e-10)
    assert report.richardson is not None
    assert report.richardson.extrapolated_value == pytest.approx(2.0, abs=1e-10)
    assert report.gci is None
    assert any(w.code == "EVVE_UNEQUAL_RATIO_GCI_UNSUPPORTED" for w in report.warnings)


def test_unequal_ratio_oscillatory_and_no_positive_root() -> None:
    obs_osc = estimate_unequal_ratio_order(2.1, 1.9, 2.5, 0.1, 0.25, 0.5)
    assert obs_osc.pattern == ConvergencePattern.OSCILLATORY
    assert obs_osc.observed_order is None

    # No positive root: d32/d21 <= ln(r23)/ln(r12)
    obs_div = estimate_unequal_ratio_order(2.0, 2.5, 2.6, 0.1, 0.25, 0.5)
    assert obs_div.pattern == ConvergencePattern.DIVERGENT
    assert obs_div.observed_order is None


def test_gate_e37_time_series_ar1_constant_trend_and_irregular() -> None:
    # Deterministic AR(1) with rho=0.5 using LCG/Box-Muller-free deterministic white-noise proxy
    import random

    rng = random.Random(101)
    n = 400
    x = 0.0
    ar1_vals: list[float] = []
    for _ in range(n):
        x = 0.5 * x + rng.gauss(0.0, 1.0)
        ar1_vals.append(x)

    res_ar1 = analyze_time_series_uncertainty(
        TimeSeriesObservation(series_id="ar1", values=tuple(ar1_vals), unit="m"),
        TimeSeriesUncertaintyPolicy(min_samples=20, fail_on_nonstationary=False),
    )
    assert res_ar1.effective_sample_size is not None
    # Theoretical n_eff ≈ n*(1-0.5)/(1+0.5) = 400/3 ≈ 133.3
    assert 60.0 <= res_ar1.effective_sample_size.effective_sample_size <= 220.0

    # Metamorphic: adding constant +100 preserves autocorrelation
    res_shifted = analyze_time_series_uncertainty(
        TimeSeriesObservation(
            series_id="ar1-shift", values=tuple(v + 100.0 for v in ar1_vals), unit="m"
        ),
        TimeSeriesUncertaintyPolicy(min_samples=20, fail_on_nonstationary=False),
    )
    assert res_ar1.autocorrelation is not None and res_shifted.autocorrelation is not None
    assert res_ar1.autocorrelation.entries[0].rho == pytest.approx(
        res_shifted.autocorrelation.entries[0].rho, abs=1e-12
    )

    # Constant series -> u_mean == 0.0
    res_const = analyze_time_series_uncertainty(
        TimeSeriesObservation(series_id="const", values=tuple([5.0] * 30), unit="m")
    )
    assert res_const.classification == ResultClassification.PASS
    assert res_const.standard_uncertainty_mean == 0.0

    # Strong linear trend -> INCONCLUSIVE
    res_trend = analyze_time_series_uncertainty(
        TimeSeriesObservation(
            series_id="trend", values=tuple(float(i) for i in range(40)), unit="m"
        )
    )
    assert res_trend.classification == ResultClassification.INCONCLUSIVE

    # Irregular timestamps -> UNSUPPORTED
    res_irreg = analyze_time_series_uncertainty(
        TimeSeriesObservation(
            series_id="irreg",
            values=tuple(float(i) for i in range(25)),
            timestamps=tuple(float(i * i) for i in range(25)),
        )
    )
    assert res_irreg.classification == ResultClassification.UNSUPPORTED


def test_phase5_cli_and_schema_security(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mc_file = tmp_path / "mc.json"
    mc_file.write_text(
        json.dumps(
            {
                "schema_version": "5.0",
                "run_id": "cli-mc-1",
                "model_id": "product",
                "inputs": [
                    {"variable_id": "x", "distribution": "normal", "mean": 2.0, "std": 0.1},
                    {"variable_id": "y", "distribution": "normal", "mean": 3.0, "std": 0.2},
                ],
                "policy": {"seed": 42, "num_samples": 2000, "num_batches": 5},
            }
        ),
        encoding="utf-8",
    )
    assert main(["uncertainty", "monte-carlo", str(mc_file), "--json"]) == EXIT_SUCCESS
    mc_out = json.loads(capsys.readouterr().out)
    assert mc_out["classification"] == "PASS"

    assert main(["uncertainty", "compare-methods", str(mc_file), "--json"]) == EXIT_SUCCESS
    cm_out = json.loads(capsys.readouterr().out)
    assert cm_out["first_order_uncertainty"] == pytest.approx(0.5)

    ts_file = tmp_path / "ts.json"
    ts_file.write_text(
        json.dumps(
            {
                "schema_version": "5.0",
                "observation": {"series_id": "cli-ts", "values": [5.0] * 25, "unit": "m"},
            }
        ),
        encoding="utf-8",
    )
    assert main(["timeseries", "analyze", str(ts_file), "--json"]) == EXIT_SUCCESS
    ts_out = json.loads(capsys.readouterr().out)
    assert ts_out["classification"] == "PASS"

    bad_mc = tmp_path / "bad_mc.json"
    bad_mc.write_text(json.dumps({"schema_version": "5.0", "unknown_k": 1}), encoding="utf-8")
    with pytest.raises(ContractError, match="Unknown key"):
        load_monte_carlo_input(bad_mc)
