"""Grid convergence, observed order, Richardson extrapolation, and GCI tests (Gate F)."""

from __future__ import annotations

import pytest

from evve import (
    ConvergencePattern,
    MeshResolution,
    QuantityOfInterest,
    RefinementLevel,
    RefinementStudy,
    ResultClassification,
    calculate_gci,
    estimate_observed_order,
    richardson_extrapolate,
    verify_refinement_study,
)
from evve.exceptions import ContractError, UnsupportedVerificationError


def _make_study(
    spacings: list[float],
    values: list[float],
    *,
    unit: str = "1",
    safety_factor: float | None = None,
    assumed_order: float | None = None,
) -> RefinementStudy:
    levels = tuple(
        RefinementLevel(
            level_id=f"lvl-{i}",
            mesh=MeshResolution(mesh_id=f"m-{i}", dimension=2, spacing=h),
            qoi=QuantityOfInterest(name="qoi", value=val, unit=unit, definition="manufactured_qoi"),
        )
        for i, (h, val) in enumerate(zip(spacings, values, strict=True))
    )
    return RefinementStudy(
        study_id="test-study",
        levels=levels,
        safety_factor=safety_factor,
        assumed_order=assumed_order,
    )


def test_gate_f28_manufactured_second_order_exact() -> None:
    """Verify f(h) = 2 + 3*h^2 at h=[0.25, 0.5, 1.0] -> [2.1875, 2.75, 5.0]."""
    study = _make_study([1.0, 0.25, 0.5], [5.0, 2.1875, 2.75])  # intentionally unsorted input
    report = verify_refinement_study(study)

    assert report.classification == ResultClassification.PASS
    assert report.ordered_spacings == (0.25, 0.5, 1.0)
    assert report.ordered_values == (2.1875, 2.75, 5.0)
    assert report.observed_order is not None
    assert report.observed_order.pattern == ConvergencePattern.MONOTONIC
    assert report.observed_order.observed_order == pytest.approx(2.0, abs=1e-12)

    assert report.richardson is not None
    assert report.richardson.extrapolated_value == pytest.approx(2.0, abs=1e-12)
    assert report.richardson.estimated_fine_error == pytest.approx(-0.1875, abs=1e-12)

    assert report.gci is not None
    assert report.gci.safety_factor == 1.25
    # GCI_12 = 1.25 * |(2.1875 - 2.75) / 2.1875| / (2^2 - 1) = 1.25 * 0.5625 / (2.1875 * 3)
    expected_gci12_rel = 1.25 * (0.5625 / 2.1875) / 3.0
    assert report.gci.gci_12_relative == pytest.approx(expected_gci12_rel, rel=1e-12)
    # Audit fix: A_abs = GCI_23_abs / (r^p * GCI_12_abs) == 1.0 for exact leading-order model
    assert report.gci.asymptotic_range_ratio == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    "order,coeff,f_exact", [(1.0, 4.0, 10.0), (3.0, -2.5, 5.0), (2.0, 1.5, 0.0)]
)
def test_manufactured_orders_and_zero_exact(order: float, coeff: float, f_exact: float) -> None:
    hs = [0.25, 0.5, 1.0]
    vals = [f_exact + coeff * (h**order) for h in hs]
    report = verify_refinement_study(_make_study(hs, vals))
    assert report.classification == ResultClassification.PASS
    assert report.observed_order is not None
    assert report.observed_order.observed_order == pytest.approx(order, abs=1e-10)
    assert report.richardson is not None
    assert report.richardson.extrapolated_value == pytest.approx(f_exact, abs=1e-10)


def test_oscillatory_divergent_equal_and_unequal_ratios() -> None:
    # Oscillatory
    r_osc = verify_refinement_study(_make_study([0.25, 0.5, 1.0], [2.1, 1.9, 2.5]))
    assert r_osc.classification == ResultClassification.INCONCLUSIVE
    assert r_osc.observed_order is not None
    assert r_osc.observed_order.pattern == ConvergencePattern.OSCILLATORY
    assert r_osc.observed_order.observed_order is None

    # Divergent
    r_div = verify_refinement_study(_make_study([0.25, 0.5, 1.0], [4.0, 2.5, 2.0]))
    assert r_div.classification == ResultClassification.FAIL
    assert r_div.observed_order is not None
    assert r_div.observed_order.pattern == ConvergencePattern.DIVERGENT

    # Equal values -> indeterminate
    r_eq = verify_refinement_study(_make_study([0.25, 0.5, 1.0], [2.0, 2.0, 2.0]))
    assert r_eq.classification == ResultClassification.INCONCLUSIVE
    assert r_eq.observed_order is not None
    assert r_eq.observed_order.pattern == ConvergencePattern.INDETERMINATE

    # Unequal refinement ratios -> UNSUPPORTED
    r_un = verify_refinement_study(_make_study([0.2, 0.3, 0.6], [2.12, 2.27, 3.08]))
    assert r_un.classification == ResultClassification.UNSUPPORTED
    assert r_un.error_code == "EVVE_UNSUPPORTED_VERIFICATION"


def test_zero_fine_value_gci_omits_relative() -> None:
    gci = calculate_gci(
        f1=0.0,
        f2=0.5,
        r=2.0,
        order=2.0,
        f3=2.0,
        three_grid_observed=True,
        order_source="observed",
    )
    assert gci.gci_12_relative is None
    assert gci.gci_12_absolute == pytest.approx(1.25 * 0.5 / 3.0)


def test_metamorphic_invariances_for_observed_order() -> None:
    f1, f2, f3 = 2.1875, 2.75, 5.0
    p_base = estimate_observed_order(f1, f2, f3, 0.25, 0.5, 1.0).observed_order
    p_scaled = estimate_observed_order(f1 * 5.0, f2 * 5.0, f3 * 5.0, 0.25, 0.5, 1.0).observed_order
    p_offset = estimate_observed_order(
        f1 + 100.0, f2 + 100.0, f3 + 100.0, 0.25, 0.5, 1.0
    ).observed_order
    assert p_base == pytest.approx(2.0, abs=1e-12)
    assert p_scaled == pytest.approx(p_base, abs=1e-12)
    assert p_offset == pytest.approx(p_base, abs=1e-12)


def test_richardson_and_gci_reject_invalid_inputs() -> None:
    with pytest.raises(ContractError):
        richardson_extrapolate(1.0, 2.0, r=1.0, order=2.0)
    with pytest.raises(ContractError):
        calculate_gci(1.0, 2.0, r=2.0, order=2.0, safety_factor=None, three_grid_observed=False)
    with pytest.raises(UnsupportedVerificationError):
        estimate_observed_order(1.0, 2.0, 3.0, 0.2, 0.3, 0.6)
