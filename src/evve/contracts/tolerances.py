"""Tolerance and comparison-mode contracts for EVVE."""

from __future__ import annotations

import math
from dataclasses import dataclass

from evve.contracts._enums import StringEnum
from evve.exceptions import ToleranceError


class ComparisonMode(StringEnum):
    """Explicit numerical comparison modes."""

    EXACT = "exact"
    ABSOLUTE = "absolute"
    RELATIVE = "relative"
    COMBINED = "combined"


class ZeroReferencePolicy(StringEnum):
    """Explicit policy for relative error when a reference value is zero."""

    REJECT = "reject"
    SCALE = "scale"
    SEPARATE = "separate"


def _validate_non_negative_finite(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToleranceError(
            f"{field_name} must be a finite non-negative number, got {type(value).__name__}.",
            details={"field": field_name},
        )
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ToleranceError(
            f"{field_name} must be finite and >= 0, got {value!r}.",
            details={"field": field_name, "value": repr(value)},
        )
    return result


@dataclass(frozen=True, slots=True)
class TolerancePolicy:
    """Explicit tolerance policy for numerical comparison.

    For combined mode, pointwise criterion is:
        ``|c - r| <= atol + rtol * |r|``

    Attributes:
        mode: Comparison mode (exact, absolute, relative, combined).
        atol: Absolute tolerance (>= 0).
        rtol: Relative tolerance (>= 0).
        alignment_atol: Coordinate alignment tolerance (>= 0).
        zero_reference_policy: Policy when r == 0 in relative error calculations.
        reference_scale: Positive nonzero scale required when zero_reference_policy == SCALE.
    """

    mode: ComparisonMode
    atol: float = 0.0
    rtol: float = 0.0
    alignment_atol: float = 0.0
    zero_reference_policy: ZeroReferencePolicy = ZeroReferencePolicy.SEPARATE
    reference_scale: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mode, ComparisonMode):
            try:
                object.__setattr__(self, "mode", ComparisonMode(self.mode))
            except ValueError as exc:
                raise ToleranceError(f"Unsupported comparison mode: {self.mode!r}") from exc

        if not isinstance(self.zero_reference_policy, ZeroReferencePolicy):
            try:
                object.__setattr__(
                    self,
                    "zero_reference_policy",
                    ZeroReferencePolicy(self.zero_reference_policy),
                )
            except ValueError as exc:
                raise ToleranceError(
                    f"Unsupported zero_reference_policy: {self.zero_reference_policy!r}"
                ) from exc

        atol = _validate_non_negative_finite(self.atol, "atol")
        rtol = _validate_non_negative_finite(self.rtol, "rtol")
        alignment_atol = _validate_non_negative_finite(self.alignment_atol, "alignment_atol")
        object.__setattr__(self, "atol", atol)
        object.__setattr__(self, "rtol", rtol)
        object.__setattr__(self, "alignment_atol", alignment_atol)

        if self.mode == ComparisonMode.EXACT and (atol != 0.0 or rtol != 0.0):
            raise ToleranceError(
                "EXACT comparison mode requires atol == 0.0 and rtol == 0.0.",
                details={"atol": atol, "rtol": rtol},
            )
        if self.mode == ComparisonMode.ABSOLUTE and rtol != 0.0:
            raise ToleranceError(
                "ABSOLUTE comparison mode requires rtol == 0.0 (use COMBINED for both).",
                details={"rtol": rtol},
            )
        if self.mode == ComparisonMode.RELATIVE and atol != 0.0:
            raise ToleranceError(
                "RELATIVE comparison mode requires atol == 0.0 (use COMBINED for both).",
                details={"atol": atol},
            )

        if self.reference_scale is not None:
            scale = _validate_non_negative_finite(self.reference_scale, "reference_scale")
            if scale <= 0.0:
                raise ToleranceError(
                    "reference_scale must be strictly positive (> 0.0).",
                    details={"reference_scale": scale},
                )
            object.__setattr__(self, "reference_scale", scale)
        elif self.zero_reference_policy == ZeroReferencePolicy.SCALE:
            raise ToleranceError(
                "reference_scale must be provided when zero_reference_policy is 'scale'."
            )
