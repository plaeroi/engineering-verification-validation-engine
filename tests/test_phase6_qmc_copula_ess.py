"""Independent, statistical, and adversarial tests for EVVE v0.6.0 (LHS, QMC, RQMC, Copula, ESS)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from evve import (
    CorrelationModel,
    CovarianceMatrix,
    ESSMethod,
    MCDistributionKind,
    MeasurementModelId,
    MonteCarloInput,
    MonteCarloPolicy,
    ResultClassification,
    SamplingStrategy,
    TimeSeriesObservation,
    TimeSeriesUncertaintyPolicy,
    analyze_time_series_uncertainty,
    run_monte_carlo,
)
from evve.cli import EXIT_SUCCESS, main


def test_ess_negative_autocorrelation_and_methods() -> None:
    rng = random.Random(2026)
    n = 300
    x = 0.0
    neg_ar1: list[float] = []
    for _ in range(n):
        x = -0.5 * x + rng.gauss(0.0, 1.0)
        neg_ar1.append(x)

    obs = TimeSeriesObservation(series_id="neg-ar1", values=tuple(neg_ar1), unit="m")

    # Conservative default: initial_positive_sequence -> n_eff == n with warning
    r_ips = analyze_time_series_uncertainty(
        obs,
        TimeSeriesUncertaintyPolicy(
            min_samples=20,
            fail_on_nonstationary=False,
            ess_method=ESSMethod.INITIAL_POSITIVE_SEQUENCE,
        ),
    )
    assert r_ips.classification == ResultClassification.PASS
    assert r_ips.effective_sample_size is not None
    assert r_ips.effective_sample_size.effective_sample_size == float(n)
    assert any(w.code == "EVVE_NEGATIVE_AUTOCORRELATION_CONSERVATIVE" for w in r_ips.warnings)

    # Geyer paired positive
    r_geyer = analyze_time_series_uncertainty(
        obs,
        TimeSeriesUncertaintyPolicy(
            min_samples=20,
            fail_on_nonstationary=False,
            ess_method=ESSMethod.GEYER_PAIRED_POSITIVE,
        ),
    )
    assert r_geyer.classification == ResultClassification.PASS
    assert r_geyer.effective_sample_size is not None
    assert r_geyer.effective_sample_size.effective_sample_size <= float(n)

    # Bartlett taper: allows negative ACF -> n_eff > n with explicit warning
    r_bart = analyze_time_series_uncertainty(
        obs,
        TimeSeriesUncertaintyPolicy(
            min_samples=20,
            fail_on_nonstationary=False,
            ess_method=ESSMethod.BARTLETT_TAPER,
        ),
    )
    assert r_bart.classification == ResultClassification.PASS
    assert r_bart.effective_sample_size is not None
    assert r_bart.effective_sample_size.effective_sample_size > float(n)
    assert any(w.code == "EVVE_ESS_EXCEEDS_N_NEGATIVE_ACF" for w in r_bart.warnings)


def test_lhs_stratification_and_accuracy() -> None:
    n = 200
    u_inp = (
        MonteCarloInput(
            variable_id="u", distribution=MCDistributionKind.UNIFORM, low=0.0, high=1.0
        ),
    )
    pol = MonteCarloPolicy(
        seed=77,
        num_samples=n,
        num_batches=5,
        sampling_strategy=SamplingStrategy.LHS,
        retain_samples=True,
    )
    res = run_monte_carlo("lhs-strat", MeasurementModelId.SUM, u_inp, pol)
    assert res.classification == ResultClassification.PASS
    assert len(res.retained_samples) == n
    # Every stratum [k/n, (k+1)/n) must contain exactly 1 sample
    strata = sorted(int(s * n) for s in res.retained_samples)
    assert strata == list(range(n))


def test_deterministic_halton_qmc_and_rqmc_replicates() -> None:
    u_inp = (
        MonteCarloInput(
            variable_id="u", distribution=MCDistributionKind.UNIFORM, low=0.0, high=1.0
        ),
    )
    qmc_a = run_monte_carlo(
        "qmc-a",
        MeasurementModelId.SUM,
        u_inp,
        MonteCarloPolicy(
            seed=1, num_samples=1024, num_batches=4, sampling_strategy=SamplingStrategy.QMC_HALTON
        ),
    )
    qmc_b = run_monte_carlo(
        "qmc-b",
        MeasurementModelId.SUM,
        u_inp,
        MonteCarloPolicy(
            seed=999, num_samples=1024, num_batches=4, sampling_strategy=SamplingStrategy.QMC_HALTON
        ),
    )
    assert qmc_a.summary is not None and qmc_b.summary is not None
    assert qmc_a.summary.mcse is None
    assert qmc_a.summary.mean == qmc_b.summary.mean  # deterministic regardless of seed
    assert qmc_a.summary.mean == pytest.approx(0.5, abs=1e-3)

    # RQMC on nonlinear product X~N(2, 0.1^2), Y~N(3, 0.2^2), Z=XY
    prod_inps = (
        MonteCarloInput(variable_id="X", distribution=MCDistributionKind.NORMAL, mean=2.0, std=0.1),
        MonteCarloInput(variable_id="Y", distribution=MCDistributionKind.NORMAL, mean=3.0, std=0.2),
    )
    rqmc = run_monte_carlo(
        "rqmc-prod",
        MeasurementModelId.PRODUCT,
        prod_inps,
        MonteCarloPolicy(
            seed=321,
            num_samples=8000,
            num_batches=8,
            sampling_strategy=SamplingStrategy.RQMC_HALTON,
            num_replicates=8,
        ),
    )
    assert rqmc.classification == ResultClassification.PASS
    assert rqmc.summary is not None and rqmc.diagnostics is not None
    assert rqmc.summary.mcse is not None and rqmc.summary.mcse > 0.0
    assert rqmc.diagnostics.rqmc_replicate_means is not None
    assert len(rqmc.diagnostics.rqmc_replicate_means) == 8
    assert rqmc.summary.mean == pytest.approx(6.0, abs=0.01)
    assert rqmc.summary.std == pytest.approx(math.sqrt(0.2504), rel=0.03)


def test_gaussian_copula_non_gaussian_and_singular_psd() -> None:
    # Uniform(0,1) marginals with positive correlation rho = 0.8
    inps = (
        MonteCarloInput(
            variable_id="u1", distribution=MCDistributionKind.UNIFORM, low=0.0, high=1.0
        ),
        MonteCarloInput(
            variable_id="u2", distribution=MCDistributionKind.UNIFORM, low=0.0, high=1.0
        ),
    )
    cov = CovarianceMatrix(variable_names=("u1", "u2"), matrix=((1.0, 0.8), (0.8, 1.0)))
    r_cop = run_monte_carlo(
        "copula-u",
        MeasurementModelId.SUM,
        inps,
        MonteCarloPolicy(
            seed=42,
            num_samples=10_000,
            num_batches=5,
            sampling_strategy=SamplingStrategy.LHS,
            correlation_model=CorrelationModel.GAUSSIAN_COPULA,
        ),
        covariance=cov,
    )
    assert r_cop.classification == ResultClassification.PASS
    assert r_cop.summary is not None
    # Independent Var(U1+U2) = 1/6 ≈ 0.1667 (SD ≈ 0.408); with rho=0.8, SD ≈ 0.545
    assert r_cop.summary.std > 0.50

    # Zero variance in Gaussian copula -> ERROR
    bad_cov = CovarianceMatrix(variable_names=("u1", "u2"), matrix=((0.0, 0.0), (0.0, 1.0)))
    r_bad_cop = run_monte_carlo(
        "copula-bad",
        MeasurementModelId.SUM,
        inps,
        MonteCarloPolicy(
            seed=42, num_samples=100, correlation_model=CorrelationModel.GAUSSIAN_COPULA
        ),
        covariance=bad_cov,
    )
    assert r_bad_cop.classification == ResultClassification.ERROR

    # Singular rank-1 PSD covariance in MULTIVARIATE_NORMAL: [[4, 2], [2, 1]] -> SD(X+Y) = 3.0
    n_inps = (
        MonteCarloInput(variable_id="x", distribution=MCDistributionKind.NORMAL, mean=0.0, std=2.0),
        MonteCarloInput(variable_id="y", distribution=MCDistributionKind.NORMAL, mean=0.0, std=1.0),
    )
    sing_cov = CovarianceMatrix(variable_names=("x", "y"), matrix=((4.0, 2.0), (2.0, 1.0)))
    r_sing = run_monte_carlo(
        "mvn-sing",
        MeasurementModelId.SUM,
        n_inps,
        MonteCarloPolicy(seed=17, num_samples=5000, sampling_strategy=SamplingStrategy.LHS),
        covariance=sing_cov,
    )
    assert r_sing.classification == ResultClassification.PASS
    assert r_sing.summary is not None
    assert r_sing.summary.std == pytest.approx(3.0, rel=0.03)


def test_phase6_schema_v6_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mc6 = tmp_path / "mc6.json"
    mc6.write_text(
        json.dumps(
            {
                "schema_version": "6.0",
                "run_id": "cli-rqmc-copula",
                "model_id": "sum",
                "inputs": [
                    {"variable_id": "a", "distribution": "uniform", "low": 0.0, "high": 1.0},
                    {
                        "variable_id": "b",
                        "distribution": "triangular",
                        "center": 0.5,
                        "half_width": 0.5,
                    },
                ],
                "covariance": {
                    "variable_names": ["a", "b"],
                    "matrix": [[1.0, 0.5], [0.5, 1.0]],
                },
                "policy": {
                    "seed": 123,
                    "num_samples": 1600,
                    "num_batches": 4,
                    "sampling_strategy": "rqmc_halton",
                    "correlation_model": "gaussian_copula",
                    "num_replicates": 8,
                },
            }
        ),
        encoding="utf-8",
    )
    assert main(["uncertainty", "monte-carlo", str(mc6), "--json"]) == EXIT_SUCCESS
    out = json.loads(capsys.readouterr().out)
    assert out["schema_version"] == "6.0"
    assert out["classification"] == "PASS"
    assert out["diagnostics"]["sampling_strategy"] == "rqmc_halton"
    assert out["diagnostics"]["correlation_model"] == "gaussian_copula"
