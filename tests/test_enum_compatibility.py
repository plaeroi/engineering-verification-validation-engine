"""Preserve pre-existing public enum display while retaining JSON string values."""

import json

import pytest

from evve.contracts import ComparisonMode, ResultClassification, VerificationCategory


@pytest.mark.parametrize(
    ("member", "display", "json_value"),
    [
        (ComparisonMode.EXACT, "ComparisonMode.EXACT", '"exact"'),
        (ResultClassification.PASS, "ResultClassification.PASS", '"PASS"'),
        (
            VerificationCategory.REGRESSION_CHECK,
            "VerificationCategory.REGRESSION_CHECK",
            '"regression_check"',
        ),
    ],
)
def test_enum_display_and_serialization_compatibility(
    member: object, display: str, json_value: str
) -> None:
    assert str(member) == display
    assert f"{member}" == display
    assert json.dumps(member) == json_value
