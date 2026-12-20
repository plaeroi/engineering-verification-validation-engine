"""Contract validation tests for EVVE (Gate H.31)."""

from __future__ import annotations

import math

import pytest

from evve.contracts import (
    ComparisonMode,
    PhysicalQuantity,
    TolerancePolicy,
    VerificationCase,
    VerificationDataset,
)
from evve.contracts._validators import MAX_DATASET_SAMPLES
from evve.exceptions import ContractError, ResourceLimitError, ToleranceError


def test_physical_quantity_scalar_and_array() -> None:
    q_scalar = PhysicalQuantity(value=3.5, unit="m", name="length")
    assert q_scalar.is_scalar is True
    assert q_scalar.is_dimensionless is False

    q_arr = PhysicalQuantity(value=[1.0, 2.0, 3.0], unit="1", name="ratio")
    assert q_arr.is_scalar is False
    assert q_arr.is_dimensionless is True
    assert q_arr.value == (1.0, 2.0, 3.0)


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf, True, False, "1.0"])
def test_physical_quantity_rejects_invalid_values(bad_value: object) -> None:
    with pytest.raises(ContractError):
        PhysicalQuantity(value=bad_value, unit="m", name="bad")  # type: ignore[arg-type]


def test_physical_quantity_rejects_empty_array() -> None:
    with pytest.raises(ContractError):
        PhysicalQuantity(value=[], unit="m", name="empty")


def test_dataset_valid_1d_and_2d() -> None:
    ds1 = VerificationDataset(
        dataset_id="ds1",
        independent=[0.0, 1.0, 2.0],
        dependent=[10.0, 20.0, 30.0],
        independent_unit="s",
        dependent_unit="m",
    )
    assert ds1.sample_count == 3
    assert ds1.component_count == 1
    assert ds1.is_sorted is True

    ds2 = VerificationDataset(
        dataset_id="ds2",
        independent=[0.0, 1.0],
        dependent=[[1.0, 2.0], [3.0, 4.0]],
        independent_unit="s",
        dependent_unit="m/s",
        component_labels=("vx", "vy"),
    )
    assert ds2.sample_count == 2
    assert ds2.component_count == 2
    assert ds2.flat_dependent() == (1.0, 2.0, 3.0, 4.0)


def test_dataset_rejects_length_mismatch_and_empty() -> None:
    with pytest.raises(ContractError, match="length mismatch"):
        VerificationDataset(
            dataset_id="bad_len",
            independent=[0.0, 1.0],
            dependent=[1.0],
            independent_unit="s",
            dependent_unit="m",
        )
    with pytest.raises(ContractError, match="non-empty"):
        VerificationDataset(
            dataset_id="empty",
            independent=[],
            dependent=[],
            independent_unit="s",
            dependent_unit="m",
        )


def test_dataset_rejects_nonfinite_and_bool() -> None:
    with pytest.raises(ContractError):
        VerificationDataset(
            dataset_id="nan",
            independent=[0.0, math.nan],
            dependent=[1.0, 2.0],
            independent_unit="s",
            dependent_unit="m",
        )
    with pytest.raises(ContractError):
        VerificationDataset(
            dataset_id="bool",
            independent=[0.0, 1.0],
            dependent=[1.0, True],
            independent_unit="s",
            dependent_unit="m",
        )


def test_dataset_duplicate_and_sorted_policies() -> None:
    with pytest.raises(ContractError, match="duplicate"):
        VerificationDataset(
            dataset_id="dup",
            independent=[1.0, 1.0],
            dependent=[2.0, 3.0],
            independent_unit="s",
            dependent_unit="m",
        )
    ds_dup = VerificationDataset(
        dataset_id="dup_ok",
        independent=[1.0, 1.0],
        dependent=[2.0, 3.0],
        independent_unit="s",
        dependent_unit="m",
        allow_duplicates=True,
    )
    assert ds_dup.sample_count == 2

    with pytest.raises(ContractError, match="sorted"):
        VerificationDataset(
            dataset_id="unsorted",
            independent=[2.0, 1.0],
            dependent=[4.0, 2.0],
            independent_unit="s",
            dependent_unit="m",
            require_sorted=True,
        )


def test_dataset_rejects_oversized_array() -> None:
    n = MAX_DATASET_SAMPLES + 1
    with pytest.raises(ResourceLimitError):
        VerificationDataset(
            dataset_id="too_big",
            independent=list(range(n)),
            dependent=[0.0] * n,
            independent_unit="1",
            dependent_unit="1",
        )


def test_dataset_rejects_bad_component_labels() -> None:
    with pytest.raises(ContractError, match="component_labels"):
        VerificationDataset(
            dataset_id="bad_labels",
            independent=[0.0, 1.0],
            dependent=[[1.0, 2.0], [3.0, 4.0]],
            independent_unit="s",
            dependent_unit="m/s",
            component_labels=("vx",),
        )


def test_unknown_verification_category_rejected() -> None:
    ds = VerificationDataset(
        dataset_id="ds",
        independent=[0.0],
        dependent=[1.0],
        independent_unit="1",
        dependent_unit="1",
    )
    with pytest.raises(ContractError, match="Unknown verification category"):
        VerificationCase(
            case_id="c1",
            case_name="Bad Cat",
            category="made_up_category",  # type: ignore[arg-type]
            candidate=ds,
            tolerance_policy=TolerancePolicy(mode=ComparisonMode.EXACT),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": ComparisonMode.EXACT, "atol": 1e-3},
        {"mode": ComparisonMode.ABSOLUTE, "atol": -1.0},
        {"mode": ComparisonMode.ABSOLUTE, "atol": math.nan},
        {"mode": ComparisonMode.ABSOLUTE, "atol": math.inf},
        {"mode": ComparisonMode.RELATIVE, "rtol": 1e-3, "atol": 1e-6},
        {"mode": ComparisonMode.ABSOLUTE, "atol": 1e-3, "rtol": 1e-3},
    ],
)
def test_invalid_tolerance_policies(kwargs: dict[str, object]) -> None:
    with pytest.raises(ToleranceError):
        TolerancePolicy(**kwargs)  # type: ignore[arg-type]
