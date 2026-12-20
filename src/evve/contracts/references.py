"""Analytical and reference specification contracts for EVVE."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from evve.contracts._validators import validate_finite_float, validate_non_empty_str
from evve.exceptions import ContractError


@dataclass(frozen=True, slots=True)
class AnalyticalReferenceSpec:
    """Specification of a registered analytical reference for a verification case.

    Attributes:
        reference_id: Registered identifier (e.g. ``"constant"``, ``"linear"``).
        parameters: Mapping of parameter names to finite numeric values.
        independent_unit: Expected unit of independent variable.
        output_unit: Unit of evaluated output quantity.
        output_quantity: Name of output quantity.
        domain_min: Optional explicit lower bound on evaluation domain.
        domain_max: Optional explicit upper bound on evaluation domain.
        coordinate_frame: Optional coordinate frame identifier.
        assumptions: Explicit scientific/modeling assumptions.
        provenance: Optional provenance description.
    """

    reference_id: str
    parameters: Mapping[str, float] = field(default_factory=dict)
    independent_unit: str = "1"
    output_unit: str = "1"
    output_quantity: str = "y"
    domain_min: float | None = None
    domain_max: float | None = None
    coordinate_frame: str | None = None
    assumptions: tuple[str, ...] = ()
    provenance: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "reference_id", validate_non_empty_str(self.reference_id, "reference_id")
        )
        object.__setattr__(
            self,
            "independent_unit",
            validate_non_empty_str(self.independent_unit, "independent_unit"),
        )
        object.__setattr__(
            self, "output_unit", validate_non_empty_str(self.output_unit, "output_unit")
        )
        object.__setattr__(
            self,
            "output_quantity",
            validate_non_empty_str(self.output_quantity, "output_quantity"),
        )

        if not isinstance(self.parameters, Mapping):
            raise ContractError(
                "parameters must be a mapping of parameter names to finite numbers."
            )
        validated_params: dict[str, float] = {}
        for k, v in self.parameters.items():
            key = validate_non_empty_str(k, "parameter_name")
            validated_params[key] = validate_finite_float(v, f"parameters[{key}]")
        object.__setattr__(self, "parameters", validated_params)

        d_min = (
            validate_finite_float(self.domain_min, "domain_min")
            if self.domain_min is not None
            else None
        )
        d_max = (
            validate_finite_float(self.domain_max, "domain_max")
            if self.domain_max is not None
            else None
        )
        if d_min is not None and d_max is not None and d_min > d_max:
            raise ContractError(
                f"domain_min ({d_min}) cannot exceed domain_max ({d_max}).",
                details={"domain_min": d_min, "domain_max": d_max},
            )
        object.__setattr__(self, "domain_min", d_min)
        object.__setattr__(self, "domain_max", d_max)

        if self.coordinate_frame is not None:
            object.__setattr__(
                self,
                "coordinate_frame",
                validate_non_empty_str(self.coordinate_frame, "coordinate_frame"),
            )
        if self.provenance is not None:
            object.__setattr__(
                self, "provenance", validate_non_empty_str(self.provenance, "provenance")
            )
        object.__setattr__(
            self,
            "assumptions",
            tuple(
                validate_non_empty_str(a, f"assumptions[{i}]")
                for i, a in enumerate(self.assumptions)
            ),
        )


@dataclass(frozen=True, slots=True)
class AnalyticalReferenceMetadata:
    """Self-describing metadata for a registered analytical reference function."""

    reference_id: str
    model_id: str
    expression: str
    parameters: tuple[str, ...]
    assumptions: tuple[str, ...]
    domain_description: str
    output_semantics: str
    unit_policy: str
    provenance: str
