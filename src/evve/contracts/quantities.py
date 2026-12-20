"""Physical quantity contract for EVVE."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from evve.contracts._validators import (
    MAX_DATASET_SAMPLES,
    validate_finite_float,
    validate_non_empty_str,
)
from evve.exceptions import ContractError, ResourceLimitError


@dataclass(frozen=True, slots=True)
class PhysicalQuantity:
    """Typed physical quantity representing a finite scalar or bounded 1D array with unit.

    Attributes:
        value: Finite scalar float or non-empty tuple of finite floats.
        unit: Explicit unit string (use ``"1"`` or ``"dimensionless"`` for dimensionless).
        name: Quantity name.
        description: Optional human-readable description.
        coordinate_frame: Optional coordinate frame identifier.
        provenance_ref: Optional provenance identifier.
    """

    value: float | tuple[float, ...]
    unit: str
    name: str
    description: str | None = None
    coordinate_frame: str | None = None
    provenance_ref: str | None = None

    def __post_init__(self) -> None:
        validated_unit = validate_non_empty_str(self.unit, "unit")
        validated_name = validate_non_empty_str(self.name, "name")
        object.__setattr__(self, "unit", validated_unit)
        object.__setattr__(self, "name", validated_name)

        if self.description is not None:
            validate_non_empty_str(self.description, "description")
        if self.coordinate_frame is not None:
            validate_non_empty_str(self.coordinate_frame, "coordinate_frame")
        if self.provenance_ref is not None:
            validate_non_empty_str(self.provenance_ref, "provenance_ref")

        if isinstance(self.value, (list, tuple)):
            if len(self.value) == 0:
                raise ContractError(
                    "PhysicalQuantity array value must be non-empty.",
                    details={"field": "value"},
                )
            if len(self.value) > MAX_DATASET_SAMPLES:
                raise ResourceLimitError(
                    (
                        f"PhysicalQuantity sample count {len(self.value)} "
                        f"exceeds limit {MAX_DATASET_SAMPLES}."
                    ),
                    details={"count": len(self.value), "limit": MAX_DATASET_SAMPLES},
                )
            normalized = tuple(
                validate_finite_float(item, f"value[{idx}]") for idx, item in enumerate(self.value)
            )
            object.__setattr__(self, "value", normalized)
        elif isinstance(self.value, Sequence) and not isinstance(self.value, (str, bytes)):
            seq = list(self.value)
            if len(seq) == 0:
                raise ContractError(
                    "PhysicalQuantity array value must be non-empty.",
                    details={"field": "value"},
                )
            if len(seq) > MAX_DATASET_SAMPLES:
                raise ResourceLimitError(
                    (
                        f"PhysicalQuantity sample count {len(seq)} "
                        f"exceeds limit {MAX_DATASET_SAMPLES}."
                    ),
                    details={"count": len(seq), "limit": MAX_DATASET_SAMPLES},
                )
            normalized = tuple(
                validate_finite_float(item, f"value[{idx}]") for idx, item in enumerate(seq)
            )
            object.__setattr__(self, "value", normalized)
        else:
            scalar = validate_finite_float(self.value, "value")
            object.__setattr__(self, "value", scalar)

    @property
    def is_scalar(self) -> bool:
        """Return True if the quantity holds a scalar value."""
        return isinstance(self.value, float)

    @property
    def is_dimensionless(self) -> bool:
        """Return True if the quantity is explicitly dimensionless."""
        return self.unit in {"1", "dimensionless"}
