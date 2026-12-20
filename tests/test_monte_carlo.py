"""Deterministic Monte Carlo and nonlinear UQ tests for EVVE v0.5.0."""

from __future__ import annotations

import math

import pytest

from evve import (
    CovarianceMatrix,
    MCDistributionKind,
    MCFailurePolicy,
    MeasurementModelId,
    MonteCarloInput,
    MonteCarloPolicy,
    ResultClassification,
    compare_uncertainty_methods,
    run_monte_carlo,
)


def test_mc_reproducibility_and_seed_sensitivity() -> None:
    inputs = (
        MonteCarloInput(
            variable_id="x", distribution=MCDistributionKind.NORMAL, mean=10.0, std=2.0
        ),
    )
    r1 = run_monte_carlo(
        "mc-1", MeasurementModelId.SUM, inputs, MonteCarloPolicy(seed=42, num_samples=500)
    )
    r2 = run_monte_carlo(
        "mc-1", MeasurementModelId.SUM, inputs, MonteCarloPolicy(seed=42, num_samples=500)
    )
    r3 = run_monte_carlo(
        "mc-1", MeasurementModelId.SUM, inputs, MonteCarloPolicy(seed=99, num_samples=500)
    )

    assert r1.classification == ResultClassification.PASS
    assert r1.summary is not None and r2.summary is not None and r3.summary is not None
    assert r1.summary.mean == r2.summary.mean
    assert r1.evidence_digest == r2.evidence_digest
    assert r1.summary.mean != r3.summary.mean


def test_gate_c22_product_nonlinear_reference_fixture() -> None:
    """X~N(2, 0.1^2), Y~N(3, 0.2^2), Z=XY -> E[Z]=6, SD(Z)=sqrt(0.2504) vs FO=0.5."""
    inputs = (
        MonteCarloInput(variable_id="X", distribution=MCDistributionKind.NORMAL, mean=2.0, std=0.1),
        MonteCarloInput(variable_id="Y", distribution=MCDistributionKind.NORMAL, mean=3.0, std=0.2),
    )
    pol = MonteCarloPolicy(seed=12345, num_samples=50_000, num_batches=10)
    cmp_res = compare_uncertainty_methods("mc-prod", MeasurementModelId.PRODUCT, inputs, pol)

    assert cmp_res.classification == ResultClassification.PASS
    assert cmp_res.first_order_value == pytest.approx(6.0)
    assert cmp_res.first_order_uncertainty == pytest.approx(0.5)
    expected_sd = math.sqrt(0.2504)
    assert cmp_res.mc_mean == pytest.approx(6.0, abs=4.0 * cmp_res.mc_se + 1e-4)
    assert cmp_res.mc_std == pytest.approx(expected_sd, rel=0.02)


def test_uniform_triangular_and_empirical_distributions() -> None:
    u_inp = (
        MonteCarloInput(
            variable_id="u", distribution=MCDistributionKind.UNIFORM, low=-6.0, high=6.0
        ),
    )
    r_u = run_monte_carlo(
        "mc-u", MeasurementModelId.SUM, u_inp, MonteCarloPolicy(seed=7, num_samples=20_000)
    )
    assert r_u.summary is not None
    assert r_u.summary.std == pytest.approx(6.0 / math.sqrt(3.0), rel=0.03)

    t_inp = (
        MonteCarloInput(
            variable_id="t", distribution=MCDistributionKind.TRIANGULAR, center=0.0, half_width=6.0
        ),
    )
    r_t = run_monte_carlo(
        "mc-t", MeasurementModelId.SUM, t_inp, MonteCarloPolicy(seed=7, num_samples=20_000)
    )
    assert r_t.summary is not None
    assert r_t.summary.std == pytest.approx(6.0 / math.sqrt(6.0), rel=0.03)

    e_inp = (
        MonteCarloInput(
            variable_id="e",
            distribution=MCDistributionKind.EMPIRICAL,
            empirical_values=(1.0, 2.0, 3.0),
            empirical_probs=(0.25, 0.5, 0.25),
        ),
    )
    r_e = run_monte_carlo(
        "mc-e", MeasurementModelId.SUM, e_inp, MonteCarloPolicy(seed=7, num_samples=10_000)
    )
    assert r_e.summary is not None
    assert r_e.summary.mean == pytest.approx(2.0, abs=0.05)


def test_correlated_normal_sampling_and_non_gaussian_unsupported() -> None:
    inputs = (
        MonteCarloInput(variable_id="x", distribution=MCDistributionKind.NORMAL, mean=0.0, std=2.0),
        MonteCarloInput(variable_id="y", distribution=MCDistributionKind.NORMAL, mean=0.0, std=3.0),
    )
    # Var(x + y) = 4 + 9 + 2*1 = 15
    cov = CovarianceMatrix(variable_names=("x", "y"), matrix=((4.0, 1.0), (1.0, 9.0)))
    r = run_monte_carlo(
        "mc-corr",
        MeasurementModelId.SUM,
        inputs,
        MonteCarloPolicy(seed=11, num_samples=30_000),
        covariance=cov,
    )
    assert r.classification == ResultClassification.PASS
    assert r.summary is not None
    assert r.summary.std == pytest.approx(math.sqrt(15.0), rel=0.03)

    # Correlated non-Gaussian -> UNSUPPORTED
    bad_inputs = (
        MonteCarloInput(
            variable_id="x", distribution=MCDistributionKind.UNIFORM, low=-1.0, high=1.0
        ),
        MonteCarloInput(variable_id="y", distribution=MCDistributionKind.NORMAL, mean=0.0, std=3.0),
    )
    r_unsup = run_monte_carlo(
        "mc-bad",
        MeasurementModelId.SUM,
        bad_inputs,
        MonteCarloPolicy(seed=11, num_samples=100),
        covariance=cov,
    )
    assert r_unsup.classification == ResultClassification.UNSUPPORTED


def test_ratio_domain_failure_and_linear_combination_metamorphic() -> None:
    # Deterministic zero denominator via empirical value 0.0
    inputs_zero = (
        MonteCarloInput(
            variable_id="num", distribution=MCDistributionKind.NORMAL, mean=1.0, std=0.1
        ),
        MonteCarloInput(
            variable_id="den",
            distribution=MCDistributionKind.EMPIRICAL,
            empirical_values=(0.0, 2.0),
            empirical_probs=(0.5, 0.5),
        ),
    )
    r_rej = run_monte_carlo(
        "mc-rat-rej",
        MeasurementModelId.RATIO,
        inputs_zero,
        MonteCarloPolicy(seed=5, num_samples=100, failure_policy=MCFailurePolicy.REJECT_RUN),
    )
    assert r_rej.classification == ResultClassification.ERROR

    r_inc = run_monte_carlo(
        "mc-rat-inc",
        MeasurementModelId.RATIO,
        inputs_zero,
        MonteCarloPolicy(seed=5, num_samples=100, failure_policy=MCFailurePolicy.RECORD_INCOMPLETE),
    )
    assert r_inc.classification == ResultClassification.INCONCLUSIVE
    assert r_inc.summary is not None and r_inc.summary.invalid_count > 0

    # Metamorphic scaling: LINEAR_COMBINATION with weights [3.0] scales std by 3.0
    in1 = (
        MonteCarloInput(variable_id="x", distribution=MCDistributionKind.NORMAL, mean=2.0, std=0.5),
    )
    ra = run_monte_carlo(
        "a",
        MeasurementModelId.LINEAR_COMBINATION,
        in1,
        MonteCarloPolicy(seed=9, num_samples=1000),
        weights=[1.0],
    )
    rb = run_monte_carlo(
        "b",
        MeasurementModelId.LINEAR_COMBINATION,
        in1,
        MonteCarloPolicy(seed=9, num_samples=1000),
        weights=[3.0],
    )
    assert ra.summary is not None and rb.summary is not None
    assert rb.summary.std == pytest.approx(3.0 * ra.summary.std, rel=1e-12)
