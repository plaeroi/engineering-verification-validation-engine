"""Measurement uncertainty, covariance, and first-order propagation tests (Gate G.36-G.45, G.50)."""

from __future__ import annotations

import math

import pytest

from evve import (
    CovarianceMatrix,
    DistributionType,
    EvaluationType,
    MeasurementModelId,
    UncertaintyComponent,
    combine_uncertainties,
    evaluate_type_a_uncertainty,
    evaluate_type_b_uncertainty,
    propagate_uncertainty,
    validate_covariance_matrix,
)
from evve.exceptions import ContractError, UnsupportedVerificationError


def test_gate_g36_type_a_reference_fixture() -> None:
    """[8, 10, 12] -> mean=10, s=2, u_A=2/sqrt(3)."""
    res = evaluate_type_a_uncertainty([8.0, 10.0, 12.0], unit="m")
    assert res.sample_count == 3
    assert res.mean == pytest.approx(10.0, abs=1e-14)
    assert res.sample_std == pytest.approx(2.0, abs=1e-14)
    assert res.standard_uncertainty_mean == pytest.approx(2.0 / math.sqrt(3.0), rel=1e-14)
    assert res.degrees_of_freedom == 2


def test_gate_g37_g38_type_b_fixtures() -> None:
    u_unif = evaluate_type_b_uncertainty(DistributionType.UNIFORM, 6.0, unit="m")
    assert u_unif.standard_uncertainty == pytest.approx(6.0 / math.sqrt(3.0), rel=1e-14)

    u_tri = evaluate_type_b_uncertainty(DistributionType.TRIANGULAR, 6.0, unit="m")
    assert u_tri.standard_uncertainty == pytest.approx(6.0 / math.sqrt(6.0), rel=1e-14)

    u_norm = evaluate_type_b_uncertainty(DistributionType.NORMAL, 2.5, unit="m")
    assert u_norm.standard_uncertainty == pytest.approx(2.5, abs=1e-14)


def test_gate_g39_g40_independent_and_correlated_combination() -> None:
    # G.39: u1=3, u2=4 -> u_c=5
    c1 = UncertaintyComponent(
        component_id="u1",
        evaluation_type=EvaluationType.TYPE_A,
        distribution=DistributionType.EMPIRICAL_MEAN,
        standard_uncertainty=3.0,
        unit="m",
    )
    c2 = UncertaintyComponent(
        component_id="u2",
        evaluation_type=EvaluationType.TYPE_B,
        distribution=DistributionType.NORMAL,
        standard_uncertainty=4.0,
        unit="m",
    )
    budget = combine_uncertainties("length", [c1, c2], coverage_factor=2.0)
    assert budget.combined_standard_uncertainty == pytest.approx(5.0, abs=1e-14)
    assert budget.expanded_uncertainty == pytest.approx(10.0, abs=1e-14)

    # G.40: c=[1,1], Sigma=[[4,1],[1,9]] -> u_c^2 = 15, u_c = sqrt(15)
    cov = CovarianceMatrix(variable_names=("u1", "u2"), matrix=((4.0, 1.0), (1.0, 9.0)), unit="m^2")
    budget_corr = combine_uncertainties("length", [c1, c2], covariance=cov)
    assert budget_corr.combined_standard_uncertainty == pytest.approx(math.sqrt(15.0), rel=1e-14)

    # Declared correlated without covariance -> UNSUPPORTED
    c_corr_only = UncertaintyComponent(
        component_id="u1",
        evaluation_type=EvaluationType.TYPE_B,
        distribution=DistributionType.NORMAL,
        standard_uncertainty=3.0,
        unit="m",
        correlated=True,
    )
    with pytest.raises(UnsupportedVerificationError):
        combine_uncertainties("length", [c_corr_only, c2])


def test_gate_g41_g42_propagation_models() -> None:
    # G.41: y = x1 - x2, u1=3, u2=4 -> u_y = 5
    res_diff = propagate_uncertainty(
        MeasurementModelId.DIFFERENCE, [10.0, 4.0], [3.0, 4.0], output_unit="m"
    )
    assert res_diff.output_value == pytest.approx(6.0)
    assert res_diff.combined_standard_uncertainty == pytest.approx(5.0, abs=1e-14)

    # G.42: y = x1 * x2, x1=2, x2=3, u1=0.1, u2=0.2 -> u_y = 0.5
    res_prod = propagate_uncertainty(
        MeasurementModelId.PRODUCT, [2.0, 3.0], [0.1, 0.2], output_unit="m^2"
    )
    assert res_prod.output_value == pytest.approx(6.0)
    assert res_prod.sensitivities == pytest.approx((3.0, 2.0))
    assert res_prod.combined_standard_uncertainty == pytest.approx(0.5, abs=1e-14)


@pytest.mark.parametrize(
    "bad_matrix",
    [
        ((4.0, 1.0), (2.0, 9.0)),  # nonsymmetric
        ((-1.0, 0.0), (0.0, 4.0)),  # negative diagonal
        ((1.0, 2.0), (2.0, 1.0)),  # indefinite & |corr| > 1
        ((4.0, 3.0), (3.0, 2.0)),  # indefinite (det = -1 < 0)
    ],
)
def test_gate_g45_invalid_covariance_rejected(bad_matrix: tuple[tuple[float, ...], ...]) -> None:
    cov = CovarianceMatrix(variable_names=("a", "b"), matrix=bad_matrix)
    with pytest.raises(ContractError):
        validate_covariance_matrix(cov)


def test_gate_g50_metamorphic_uncertainty_invariants() -> None:
    obs = [8.0, 10.0, 12.0]
    r_base = evaluate_type_a_uncertainty(obs)
    r_reord = evaluate_type_a_uncertainty([12.0, 8.0, 10.0])
    r_shift = evaluate_type_a_uncertainty([x + 100.0 for x in obs])
    r_scale = evaluate_type_a_uncertainty([x * 3.0 for x in obs])

    assert r_reord.standard_uncertainty_mean == pytest.approx(r_base.standard_uncertainty_mean)
    assert r_shift.sample_std == pytest.approx(r_base.sample_std)
    assert r_scale.standard_uncertainty_mean == pytest.approx(
        3.0 * r_base.standard_uncertainty_mean
    )

    # Permuting covariance rows/columns + sensitivities preserves propagated variance
    cov1 = CovarianceMatrix(variable_names=("x", "y"), matrix=((4.0, 1.0), (1.0, 9.0)))
    cov2 = CovarianceMatrix(variable_names=("y", "x"), matrix=((9.0, 1.0), (1.0, 4.0)))
    p1 = propagate_uncertainty(
        MeasurementModelId.LINEAR_COMBINATION, [1.0, 2.0], covariance=cov1, weights=[2.0, 3.0]
    )
    p2 = propagate_uncertainty(
        MeasurementModelId.LINEAR_COMBINATION, [2.0, 1.0], covariance=cov2, weights=[3.0, 2.0]
    )
    assert p1.combined_variance == pytest.approx(p2.combined_variance, rel=1e-14)


def test_audit_large_offset_type_a_and_cov_name_mismatch() -> None:
    # Large offset: 1e9 + [8, 10, 12] must still give sample_std == 2.0
    r_big = evaluate_type_a_uncertainty([1e9 + 8.0, 1e9 + 10.0, 1e9 + 12.0], unit="m")
    assert r_big.sample_std == pytest.approx(2.0, abs=1e-6)
    assert r_big.standard_uncertainty_mean == pytest.approx(2.0 / math.sqrt(3.0), rel=1e-6)

    # Mismatched covariance variable names must raise ContractError
    c1 = UncertaintyComponent(
        component_id="u1",
        evaluation_type=EvaluationType.TYPE_A,
        distribution=DistributionType.EMPIRICAL_MEAN,
        standard_uncertainty=3.0,
        unit="m",
    )
    c2 = UncertaintyComponent(
        component_id="u2",
        evaluation_type=EvaluationType.TYPE_B,
        distribution=DistributionType.NORMAL,
        standard_uncertainty=4.0,
        unit="m",
    )
    bad_cov = CovarianceMatrix(variable_names=("wrong1", "wrong2"), matrix=((4.0, 0.0), (0.0, 9.0)))
    with pytest.raises(ContractError, match="must match component_ids"):
        combine_uncertainties("length", [c1, c2], covariance=bad_cov)
