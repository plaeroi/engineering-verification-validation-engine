"""Tolerance evaluation and zero-reference tests for EVVE."""

from __future__ import annotations

import pytest

from evve.contracts import ComparisonMode, TolerancePolicy, ZeroReferencePolicy
from evve.core.comparison import evaluate_tolerances
from evve.exceptions import ToleranceError


def test_exact_tolerance_mode() -> None:
    policy = TolerancePolicy(mode=ComparisonMode.EXACT)
    assert evaluate_tolerances((1.0, -2.0), (1.0, -2.0), policy).passed is True
    assert evaluate_tolerances((1.0, -2.0), (1.0, -2.0 + 1e-15), policy).passed is False


def test_absolute_tolerance_boundary() -> None:
    policy = TolerancePolicy(mode=ComparisonMode.ABSOLUTE, atol=0.5)
    assert evaluate_tolerances((1.0, 2.5), (1.0, 2.0), policy).passed is True
    assert evaluate_tolerances((1.0, 2.5001), (1.0, 2.0), policy).passed is False


def test_combined_tolerance_inequality() -> None:
    # |c - r| <= atol + rtol * |r| = 0.1 + 0.05 * 10 = 0.6
    policy = TolerancePolicy(mode=ComparisonMode.COMBINED, atol=0.1, rtol=0.05)
    assert evaluate_tolerances((10.6,), (10.0,), policy).passed is True
    assert evaluate_tolerances((10.6001,), (10.0,), policy).passed is False


def test_zero_reference_policies() -> None:
    p_reject = TolerancePolicy(
        mode=ComparisonMode.RELATIVE,
        rtol=0.01,
        zero_reference_policy=ZeroReferencePolicy.REJECT,
    )
    with pytest.raises(ToleranceError, match="undefined at zero"):
        evaluate_tolerances((0.01,), (0.0,), p_reject)

    p_scale = TolerancePolicy(
        mode=ComparisonMode.RELATIVE,
        rtol=0.01,
        zero_reference_policy=ZeroReferencePolicy.SCALE,
        reference_scale=10.0,
    )
    # bound = 0.01 * 10.0 = 0.1
    assert evaluate_tolerances((0.05,), (0.0,), p_scale).passed is True
    assert evaluate_tolerances((0.2,), (0.0,), p_scale).passed is False

    p_sep = TolerancePolicy(
        mode=ComparisonMode.RELATIVE,
        rtol=0.01,
        zero_reference_policy=ZeroReferencePolicy.SEPARATE,
    )
    assert evaluate_tolerances((0.0,), (0.0,), p_sep).passed is True
    assert evaluate_tolerances((1e-6,), (0.0,), p_sep).passed is False
