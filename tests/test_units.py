"""Unit compatibility and conversion tests for EVVE."""

from __future__ import annotations

import math

import pytest

from evve.contracts import PhysicalQuantity
from evve.core.validation import convert_quantity, convert_scalar, validate_unit_compatibility
from evve.exceptions import UnitMismatchError, UnsupportedUnitError


def test_exact_unit_match() -> None:
    assert validate_unit_compatibility("m", "m", allow_conversion=False, role="dependent") is False


def test_explicit_unit_conversion_disabled_by_default() -> None:
    with pytest.raises(UnitMismatchError, match="allow_unit_conversion is False"):
        validate_unit_compatibility("mm", "m", allow_conversion=False, role="dependent")


def test_explicit_unit_conversion_enabled() -> None:
    assert validate_unit_compatibility("mm", "m", allow_conversion=True, role="dependent") is True
    assert convert_scalar(1500.0, "mm", "m") == pytest.approx(1.5)
    assert convert_scalar(180.0, "deg", "rad") == pytest.approx(math.pi)


def test_affine_temperature_conversion_not_multiplicative() -> None:
    assert convert_scalar(0.0, "degC", "K") == pytest.approx(273.15)
    assert convert_scalar(100.0, "degC", "K") == pytest.approx(373.15)
    assert convert_scalar(273.15, "K", "degC") == pytest.approx(0.0)


def test_incompatible_and_unsupported_units_rejected() -> None:
    with pytest.raises(UnitMismatchError, match="Incompatible unit dimensions"):
        convert_scalar(1.0, "m", "s")
    with pytest.raises(UnsupportedUnitError):
        convert_scalar(1.0, "furlong", "m")


def test_frame_dependent_quantity_conversion_rejected() -> None:
    q = PhysicalQuantity(
        value=(1.0, 0.0, 0.0),
        unit="mm",
        name="velocity",
        coordinate_frame="body_frame",
    )
    with pytest.raises(UnitMismatchError, match="Coordinate-frame-dependent"):
        convert_quantity(q, "m")
