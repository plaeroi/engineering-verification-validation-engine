"""Pointwise tolerance evaluation for EVVE."""

from __future__ import annotations

from dataclasses import dataclass

from evve.contracts.tolerances import (
    ComparisonMode,
    TolerancePolicy,
    ZeroReferencePolicy,
)
from evve.exceptions import ToleranceError


@dataclass(frozen=True, slots=True)
class PointwiseComparisonOutcome:
    """Result of pointwise tolerance evaluation across all aligned components."""

    passed: bool
    passed_count: int
    failed_count: int
    max_normalized_residual: float | None


def evaluate_tolerances(
    candidate: tuple[float, ...],
    reference: tuple[float, ...],
    policy: TolerancePolicy,
) -> PointwiseComparisonOutcome:
    """Evaluate pointwise tolerance criteria for aligned candidate and reference values."""
    passed_count = 0
    failed_count = 0
    max_norm_res: float | None = None
    undefined_norm_res = False

    for idx, (c, r) in enumerate(zip(candidate, reference, strict=True)):
        err = abs(c - r)
        norm_res: float | None

        if policy.mode == ComparisonMode.EXACT:
            ok = c == r
            norm_res = 0.0 if ok else None
        elif policy.mode == ComparisonMode.ABSOLUTE:
            ok = err <= policy.atol
            norm_res = (err / policy.atol) if policy.atol > 0.0 else (0.0 if ok else None)
        elif policy.mode == ComparisonMode.RELATIVE:
            if r == 0.0:
                if policy.zero_reference_policy == ZeroReferencePolicy.REJECT:
                    raise ToleranceError(
                        f"Relative comparison is undefined at zero reference value (index {idx}).",
                        details={"index": idx, "reference": r},
                    )
                if policy.zero_reference_policy == ZeroReferencePolicy.SCALE:
                    assert policy.reference_scale is not None
                    denom = policy.reference_scale
                else:
                    # SEPARATE: cannot satisfy pure relative tolerance when r == 0 unless c == 0
                    ok = c == 0.0
                    norm_res = 0.0 if ok else None
                    if ok:
                        passed_count += 1
                    else:
                        failed_count += 1
                    if norm_res is None:
                        undefined_norm_res = True
                    elif not undefined_norm_res:
                        max_norm_res = (
                            norm_res if max_norm_res is None else max(max_norm_res, norm_res)
                        )
                    continue
            else:
                denom = abs(r)
            bound = policy.rtol * denom
            ok = err <= bound
            norm_res = (err / bound) if bound > 0.0 else (0.0 if ok else None)
        else:
            # COMBINED: |c - r| <= atol + rtol * |r|
            bound = policy.atol + policy.rtol * abs(r)
            ok = err <= bound
            norm_res = (err / bound) if bound > 0.0 else (0.0 if ok else None)

        if ok:
            passed_count += 1
        else:
            failed_count += 1
        if norm_res is None:
            undefined_norm_res = True
        elif not undefined_norm_res:
            max_norm_res = norm_res if max_norm_res is None else max(max_norm_res, norm_res)

    return PointwiseComparisonOutcome(
        passed=(failed_count == 0),
        passed_count=passed_count,
        failed_count=failed_count,
        max_normalized_residual=None if undefined_norm_res else max_norm_res,
    )
