"""Unit compatibility, coordinate frame validation, and dataset alignment for EVVE."""

from __future__ import annotations

import math
from dataclasses import dataclass

from evve.contracts.cases import ComparisonPolicy
from evve.contracts.datasets import VerificationDataset
from evve.contracts.quantities import PhysicalQuantity
from evve.exceptions import AlignmentError, UnitMismatchError, UnsupportedUnitError


@dataclass(frozen=True, slots=True)
class UnitSpec:
    """Explicit unit definition with dimension, linear scale, and affine offset to SI base."""

    dimension: str
    scale_to_base: float
    offset_to_base: float = 0.0


SUPPORTED_UNITS: dict[str, UnitSpec] = {
    # Dimensionless
    "1": UnitSpec("dimensionless", 1.0),
    "dimensionless": UnitSpec("dimensionless", 1.0),
    # Length (base: m)
    "m": UnitSpec("length", 1.0),
    "mm": UnitSpec("length", 1e-3),
    "cm": UnitSpec("length", 1e-2),
    "km": UnitSpec("length", 1e3),
    # Time (base: s)
    "s": UnitSpec("time", 1.0),
    "ms": UnitSpec("time", 1e-3),
    "us": UnitSpec("time", 1e-6),
    "min": UnitSpec("time", 60.0),
    "h": UnitSpec("time", 3600.0),
    # Mass (base: kg)
    "kg": UnitSpec("mass", 1.0),
    "g": UnitSpec("mass", 1e-3),
    # Area (base: m^2)
    "m^2": UnitSpec("area", 1.0),
    "cm^2": UnitSpec("area", 1e-4),
    "mm^2": UnitSpec("area", 1e-6),
    # Volume (base: m^3)
    "m^3": UnitSpec("volume", 1.0),
    "cm^3": UnitSpec("volume", 1e-6),
    "mm^3": UnitSpec("volume", 1e-9),
    "L": UnitSpec("volume", 1e-3),
    # Kinematics & Mechanics
    "m/s": UnitSpec("velocity", 1.0),
    "m/s^2": UnitSpec("acceleration", 1.0),
    "N": UnitSpec("force", 1.0),
    "kN": UnitSpec("force", 1e3),
    "Pa": UnitSpec("pressure", 1.0),
    "kPa": UnitSpec("pressure", 1e3),
    "MPa": UnitSpec("pressure", 1e6),
    "J": UnitSpec("energy", 1.0),
    "kJ": UnitSpec("energy", 1e3),
    "MJ": UnitSpec("energy", 1e6),
    "Hz": UnitSpec("frequency", 1.0),
    # Conservation Rates & Densities
    "kg/s": UnitSpec("mass_flow_rate", 1.0),
    "g/s": UnitSpec("mass_flow_rate", 1e-3),
    "W": UnitSpec("energy_flow_rate", 1.0),
    "kW": UnitSpec("energy_flow_rate", 1e3),
    "J/s": UnitSpec("energy_flow_rate", 1.0),
    "kJ/s": UnitSpec("energy_flow_rate", 1e3),
    "1/s": UnitSpec("scalar_rate", 1.0),
    "kg/(m^2 s)": UnitSpec("mass_flux_density", 1.0),
    "g/(m^2 s)": UnitSpec("mass_flux_density", 1e-3),
    "W/m^2": UnitSpec("energy_flux_density", 1.0),
    "J/(m^2 s)": UnitSpec("energy_flux_density", 1.0),
    "kW/m^2": UnitSpec("energy_flux_density", 1e3),
    "1/(m^2 s)": UnitSpec("scalar_flux_density", 1.0),
    "kg/(m^3 s)": UnitSpec("mass_source_density", 1.0),
    "g/(m^3 s)": UnitSpec("mass_source_density", 1e-3),
    "W/m^3": UnitSpec("energy_source_density", 1.0),
    "J/(m^3 s)": UnitSpec("energy_source_density", 1.0),
    "kW/m^3": UnitSpec("energy_source_density", 1e3),
    "1/(m^3 s)": UnitSpec("scalar_source_density", 1.0),
    # Angle (base: rad)
    "rad": UnitSpec("angle", 1.0),
    "deg": UnitSpec("angle", math.pi / 180.0),
    # Temperature (base: K, affine offset explicitly represented)
    "K": UnitSpec("temperature", 1.0, 0.0),
    "degC": UnitSpec("temperature", 1.0, 273.15),
}


def get_unit_spec(unit: str) -> UnitSpec:
    """Look up a supported unit or raise UnsupportedUnitError."""
    spec = SUPPORTED_UNITS.get(unit)
    if spec is None:
        raise UnsupportedUnitError(
            f"Unit {unit!r} is not supported in EVVE Phase 1.",
            details={"unit": unit},
        )
    return spec


def convert_scalar(value: float, from_unit: str, to_unit: str) -> float:
    """Convert a scalar value between two explicitly supported, compatible units."""
    if from_unit == to_unit:
        return value
    src = get_unit_spec(from_unit)
    dst = get_unit_spec(to_unit)
    if src.dimension != dst.dimension:
        raise UnitMismatchError(
            f"Incompatible unit dimensions: {from_unit!r} ({src.dimension}) "
            f"cannot be converted to {to_unit!r} ({dst.dimension}).",
            details={
                "from_unit": from_unit,
                "to_unit": to_unit,
                "from_dimension": src.dimension,
                "to_dimension": dst.dimension,
            },
        )
    base_value = value * src.scale_to_base + src.offset_to_base
    converted = (base_value - dst.offset_to_base) / dst.scale_to_base
    if not math.isfinite(converted):
        raise UnitMismatchError(
            f"Unit conversion from {from_unit!r} to {to_unit!r} produced non-finite value."
        )
    return converted


def convert_quantity(quantity: PhysicalQuantity, to_unit: str) -> PhysicalQuantity:
    """Convert a PhysicalQuantity to ``to_unit``, rejecting frame-dependent conversions."""
    if quantity.unit == to_unit:
        return quantity
    if quantity.coordinate_frame is not None:
        raise UnitMismatchError(
            "Coordinate-frame-dependent quantities cannot be automatically converted.",
            details={"coordinate_frame": quantity.coordinate_frame},
        )
    if isinstance(quantity.value, float):
        new_val: float | tuple[float, ...] = convert_scalar(quantity.value, quantity.unit, to_unit)
    else:
        new_val = tuple(convert_scalar(v, quantity.unit, to_unit) for v in quantity.value)
    return PhysicalQuantity(
        value=new_val,
        unit=to_unit,
        name=quantity.name,
        description=quantity.description,
        coordinate_frame=quantity.coordinate_frame,
        provenance_ref=quantity.provenance_ref,
    )


def validate_unit_compatibility(
    candidate_unit: str,
    reference_unit: str,
    *,
    allow_conversion: bool,
    role: str,
) -> bool:
    """Validate unit compatibility between candidate and reference.

    Returns:
        True if conversion is required, False if units match exactly.
    """
    if candidate_unit == reference_unit:
        return False

    src = get_unit_spec(candidate_unit)
    dst = get_unit_spec(reference_unit)

    if src.dimension != dst.dimension:
        raise UnitMismatchError(
            f"{role} unit mismatch: candidate {candidate_unit!r} ({src.dimension}) "
            f"vs reference {reference_unit!r} ({dst.dimension}).",
            details={
                "role": role,
                "candidate_unit": candidate_unit,
                "reference_unit": reference_unit,
            },
        )

    if not allow_conversion:
        raise UnitMismatchError(
            f"{role} units differ ({candidate_unit!r} vs {reference_unit!r}) "
            "and allow_unit_conversion is False.",
            details={
                "role": role,
                "candidate_unit": candidate_unit,
                "reference_unit": reference_unit,
            },
        )
    return True


def validate_frame_compatibility(
    candidate_frame: str | None,
    reference_frame: str | None,
    *,
    require_same_frame: bool,
) -> None:
    """Ensure coordinate frames match when frame checking is enabled."""
    if require_same_frame and candidate_frame != reference_frame:
        raise AlignmentError(
            f"Coordinate frame mismatch: candidate={candidate_frame!r}, "
            f"reference={reference_frame!r}.",
            details={
                "candidate_frame": candidate_frame,
                "reference_frame": reference_frame,
            },
        )


def validate_and_align_datasets(
    candidate: VerificationDataset,
    reference: VerificationDataset,
    *,
    comparison_policy: ComparisonPolicy,
    alignment_atol: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate units, frames, shapes, and pointwise coordinate alignment.

    Returns:
        Flattened ``(candidate_values, reference_values)`` in reference units.
    """
    validate_frame_compatibility(
        candidate.coordinate_frame,
        reference.coordinate_frame,
        require_same_frame=comparison_policy.require_same_frame,
    )

    if candidate.component_count != reference.component_count:
        raise AlignmentError(
            f"Component shape mismatch: candidate has {candidate.component_count} "
            f"components, reference has {reference.component_count}.",
            details={
                "candidate_components": candidate.component_count,
                "reference_components": reference.component_count,
            },
        )

    if candidate.sample_count != reference.sample_count:
        raise AlignmentError(
            f"Sample count mismatch: candidate has {candidate.sample_count} samples, "
            f"reference has {reference.sample_count} samples.",
            details={
                "candidate_samples": candidate.sample_count,
                "reference_samples": reference.sample_count,
            },
        )

    needs_indep_conv = validate_unit_compatibility(
        candidate.independent_unit,
        reference.independent_unit,
        allow_conversion=comparison_policy.allow_unit_conversion,
        role="independent",
    )
    needs_dep_conv = validate_unit_compatibility(
        candidate.dependent_unit,
        reference.dependent_unit,
        allow_conversion=comparison_policy.allow_unit_conversion,
        role="dependent",
    )

    if (needs_indep_conv or needs_dep_conv) and candidate.coordinate_frame is not None:
        raise UnitMismatchError(
            "Coordinate-frame-dependent datasets cannot be automatically unit-converted.",
            details={"coordinate_frame": candidate.coordinate_frame},
        )

    cand_x = (
        tuple(
            convert_scalar(x, candidate.independent_unit, reference.independent_unit)
            for x in candidate.independent
        )
        if needs_indep_conv
        else candidate.independent
    )

    for idx, (cx, rx) in enumerate(zip(cand_x, reference.independent, strict=True)):
        diff = abs(cx - rx)
        if diff > alignment_atol:
            raise AlignmentError(
                f"Independent coordinate mismatch at index {idx}: "
                f"candidate={cx}, reference={rx}, |diff|={diff} > alignment_atol={alignment_atol}.",
                details={
                    "index": idx,
                    "candidate_coord": cx,
                    "reference_coord": rx,
                    "alignment_atol": alignment_atol,
                },
            )

    cand_flat = candidate.flat_dependent()
    if needs_dep_conv:
        cand_flat = tuple(
            convert_scalar(y, candidate.dependent_unit, reference.dependent_unit) for y in cand_flat
        )

    ref_flat = reference.flat_dependent()
    return cand_flat, ref_flat
