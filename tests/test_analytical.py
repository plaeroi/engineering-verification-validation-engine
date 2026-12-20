"""Analytical reference library and registry tests for EVVE (Gate H.32)."""

from __future__ import annotations

import math

import pytest

from evve.contracts import AnalyticalReferenceSpec
from evve.exceptions import ContractError, UnknownReferenceError, UnsupportedDomainError
from evve.references import DEFAULT_REGISTRY


def test_registry_lists_expected_references() -> None:
    ids = DEFAULT_REGISTRY.list_ids()
    assert ids == (
        "constant",
        "exponential_decay",
        "harmonic_oscillator",
        "linear",
        "quadratic",
    )


def test_constant_linear_quadratic_references() -> None:
    ds_const = DEFAULT_REGISTRY.evaluate_spec(
        AnalyticalReferenceSpec(reference_id="constant", parameters={"C": 4.5}),
        (-2.0, 0.0, 3.0),
    )
    assert ds_const.dependent == (4.5, 4.5, 4.5)

    ds_lin = DEFAULT_REGISTRY.evaluate_spec(
        AnalyticalReferenceSpec(reference_id="linear", parameters={"a": 2.0, "b": -1.0}),
        (0.0, 1.0, 2.5),
    )
    assert ds_lin.dependent == (-1.0, 1.0, 4.0)

    ds_quad = DEFAULT_REGISTRY.evaluate_spec(
        AnalyticalReferenceSpec(
            reference_id="quadratic", parameters={"a": 1.0, "b": -3.0, "c": 2.0}
        ),
        (0.0, 1.0, 2.0, 3.0),
    )
    assert ds_quad.dependent == (2.0, 0.0, 0.0, 2.0)


def test_exponential_decay_and_domain_validation() -> None:
    ds = DEFAULT_REGISTRY.evaluate_spec(
        AnalyticalReferenceSpec(reference_id="exponential_decay", parameters={"A": 10.0, "k": 0.5}),
        (0.0, 2.0),
    )
    assert ds.dependent[0] == pytest.approx(10.0)
    assert ds.dependent[1] == pytest.approx(10.0 * math.exp(-1.0))

    with pytest.raises(UnsupportedDomainError, match="domain_min=0.0"):
        DEFAULT_REGISTRY.evaluate_spec(
            AnalyticalReferenceSpec(
                reference_id="exponential_decay", parameters={"A": 10.0, "k": 0.5}
            ),
            (-0.1, 1.0),
        )

    with pytest.raises(UnsupportedDomainError, match="k >= 0.0"):
        DEFAULT_REGISTRY.evaluate_spec(
            AnalyticalReferenceSpec(
                reference_id="exponential_decay", parameters={"A": 10.0, "k": -0.5}
            ),
            (0.0, 1.0),
        )


def test_harmonic_oscillator_reference() -> None:
    meta = DEFAULT_REGISTRY.inspect("harmonic_oscillator")
    assert any("idealized undamped" in a for a in meta.assumptions)

    ds = DEFAULT_REGISTRY.evaluate_spec(
        AnalyticalReferenceSpec(
            reference_id="harmonic_oscillator",
            parameters={"A": 2.0, "omega": math.pi, "phi": 0.0},
        ),
        (0.0, 0.5, 1.0),
    )
    assert ds.dependent[0] == pytest.approx(2.0, abs=1e-15)
    assert ds.dependent[1] == pytest.approx(0.0, abs=1e-15)
    assert ds.dependent[2] == pytest.approx(-2.0, abs=1e-15)


def test_unknown_reference_and_bad_params_rejected() -> None:
    with pytest.raises(UnknownReferenceError):
        DEFAULT_REGISTRY.inspect("nonexistent_model")

    with pytest.raises(ContractError, match="Parameter mismatch"):
        DEFAULT_REGISTRY.evaluate_spec(
            AnalyticalReferenceSpec(reference_id="linear", parameters={"a": 1.0}),
            (0.0, 1.0),
        )
