"""Independent numerical metric reference and property tests for EVVE (Gate H.33 & H.37)."""

from __future__ import annotations

import math

import pytest

from evve.contracts import ZeroReferencePolicy
from evve.core.metrics import compute_error_metrics


@pytest.mark.parametrize(
    ("candidate", "reference", "relative"),
    [
        ((1e308,) * 4, (1e308,) * 4, 0.0),
        ((9e307,) * 4, (1e308,) * 4, 0.1),
        ((0.0, 0.0, 0.0, 5e-324), (5e-324,) * 4, math.sqrt(3.0) / 2.0),
    ],
)
def test_relative_l2_avoids_reference_overflow_and_subnormal_rounding(
    candidate: tuple[float, ...], reference: tuple[float, ...], relative: float
) -> None:
    metrics = compute_error_metrics(candidate, reference, sample_count=4, component_count=1)
    assert metrics.relative_l2_error == pytest.approx(relative, rel=1e-14, abs=0.0)


def test_gate_h33_independent_metric_reference() -> None:
    """Verify against independently calculated values for r=[1,2,3], c=[1,2.5,2]."""
    r = (1.0, 2.0, 3.0)
    c = (1.0, 2.5, 2.0)

    metrics = compute_error_metrics(c, r, sample_count=3, component_count=1)

    assert metrics.max_abs_error == pytest.approx(1.0, abs=1e-15)
    assert metrics.mean_abs_error == pytest.approx(0.5, abs=1e-15)
    assert metrics.rmse == pytest.approx(math.sqrt(1.25 / 3.0), rel=1e-14)
    assert metrics.l1_norm == pytest.approx(1.5, abs=1e-15)
    assert metrics.l2_norm == pytest.approx(math.sqrt(1.25), rel=1e-14)
    assert metrics.linf_norm == pytest.approx(1.0, abs=1e-15)
    assert metrics.norm_definition == "unweighted_discrete"


@pytest.mark.parametrize(
    ("cand", "ref"),
    [
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ((1e-12, -2e-12), (1e-12, -2e-12)),
        ((1e200, -1e200), (1e200, -1e200)),
        ((-5.0, 3.25, 100.0), (-4.5, 3.0, 99.0)),
        ((1e-8, 1e8), (2e-8, 1e8 + 1.0)),
    ],
)
def test_metric_properties_parameterized(cand: tuple[float, ...], ref: tuple[float, ...]) -> None:
    m1 = compute_error_metrics(cand, ref, sample_count=len(cand), component_count=1)
    m2 = compute_error_metrics(ref, cand, sample_count=len(cand), component_count=1)

    # Non-negativity
    assert m1.max_abs_error >= 0.0
    assert m1.mean_abs_error >= 0.0
    assert m1.rmse >= 0.0
    assert m1.l1_norm >= 0.0
    assert m1.l2_norm >= 0.0
    assert m1.linf_norm >= 0.0

    # Symmetry of absolute error norms
    assert m1.max_abs_error == pytest.approx(m2.max_abs_error)
    assert m1.mean_abs_error == pytest.approx(m2.mean_abs_error)
    assert m1.l1_norm == pytest.approx(m2.l1_norm)
    assert m1.l2_norm == pytest.approx(m2.l2_norm)
    assert m1.rmse == pytest.approx(m2.rmse)

    # Identical arrays -> zero error
    m_self = compute_error_metrics(cand, cand, sample_count=len(cand), component_count=1)
    assert m_self.max_abs_error == 0.0
    assert m_self.l1_norm == 0.0
    assert m_self.l2_norm == 0.0
    assert m_self.rmse == 0.0


def test_zero_reference_metrics_never_divide_by_zero() -> None:
    metrics = compute_error_metrics(
        (0.0, 1.0),
        (0.0, 0.0),
        sample_count=2,
        component_count=1,
        zero_reference_policy=ZeroReferencePolicy.SEPARATE,
    )
    assert metrics.undefined_relative_count == 2
    assert metrics.max_relative_error is None
    assert metrics.relative_l2_error is None
