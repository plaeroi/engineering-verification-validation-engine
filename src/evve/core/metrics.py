"""Stable discrete numerical error metrics for EVVE."""

from __future__ import annotations

import math

from evve.contracts.results import ErrorMetrics
from evve.contracts.tolerances import ZeroReferencePolicy
from evve.exceptions import AlignmentError, NumericalRangeError, ToleranceError


def _finite_metric(value: float) -> float:
    if not math.isfinite(value):
        raise NumericalRangeError("Error metrics are not representable as finite floats.")
    return value


def _stable_l2(values: list[float]) -> float:
    """Compute Euclidean (L2) norm using scaling to avoid overflow/underflow."""
    if not values:
        return 0.0
    max_val = max(abs(v) for v in values)
    if max_val == 0.0:
        return 0.0
    scaled_sq = math.fsum((v / max_val) ** 2 for v in values)
    return _finite_metric(max_val * math.sqrt(scaled_sq))


def _relative_l2(diffs: list[float], reference: tuple[float, ...]) -> float | None:
    """Form the norm ratio without overflowing or rounding either norm first."""
    ref_scale = max(abs(value) for value in reference)
    if ref_scale == 0.0:
        return None
    error_scale = max(abs(value) for value in diffs)
    if error_scale == 0.0:
        return 0.0
    error_scaled_norm = math.sqrt(math.fsum((value / error_scale) ** 2 for value in diffs))
    ref_scaled_norm = math.sqrt(math.fsum((value / ref_scale) ** 2 for value in reference))
    error_mantissa, error_exponent = math.frexp(error_scale)
    ref_mantissa, ref_exponent = math.frexp(ref_scale)
    coefficient = (error_mantissa / ref_mantissa) * (error_scaled_norm / ref_scaled_norm)
    try:
        return _finite_metric(math.ldexp(coefficient, error_exponent - ref_exponent))
    except OverflowError as exc:
        raise NumericalRangeError(
            "Relative L2 error is not representable as a finite float."
        ) from exc


def compute_error_metrics(
    candidate: tuple[float, ...],
    reference: tuple[float, ...],
    *,
    sample_count: int,
    component_count: int,
    zero_reference_policy: ZeroReferencePolicy = ZeroReferencePolicy.SEPARATE,
    reference_scale: float | None = None,
) -> ErrorMetrics:
    """Compute unweighted discrete error metrics between aligned flat sequences."""
    if len(candidate) != len(reference) or len(candidate) == 0:
        raise AlignmentError(
            "Candidate and reference sequences must be non-empty and equal length."
        )

    n_total = len(candidate)
    diffs = [_finite_metric(c - r) for c, r in zip(candidate, reference, strict=True)]
    abs_errors = [abs(d) for d in diffs]

    try:
        l1_norm = _finite_metric(math.fsum(abs_errors))
    except OverflowError as exc:
        raise NumericalRangeError("Error metrics are not representable as finite floats.") from exc
    linf_norm = max(abs_errors)
    max_abs_error = linf_norm
    mean_abs_error = l1_norm / n_total

    l2_norm = _stable_l2(diffs)
    rmse = l2_norm / math.sqrt(n_total)

    relative_l2_error = _relative_l2(diffs, reference)

    undefined_relative_count = 0
    rel_errors: list[float] = []

    for err, r in zip(abs_errors, reference, strict=True):
        if r == 0.0:
            undefined_relative_count += 1
            if zero_reference_policy == ZeroReferencePolicy.SCALE:
                if reference_scale is None or reference_scale <= 0.0:
                    raise ToleranceError(
                        "reference_scale must be positive when zero_reference_policy is 'scale'."
                    )
                rel_errors.append(_finite_metric(err / reference_scale))
        else:
            rel_errors.append(_finite_metric(err / abs(r)))

    max_relative_error: float | None
    if zero_reference_policy == ZeroReferencePolicy.REJECT and undefined_relative_count > 0:
        max_relative_error = None
    elif rel_errors:
        max_relative_error = max(rel_errors)
    else:
        max_relative_error = None

    return ErrorMetrics(
        sample_count=sample_count,
        component_count=component_count,
        max_abs_error=max_abs_error,
        mean_abs_error=mean_abs_error,
        rmse=rmse,
        l1_norm=l1_norm,
        l2_norm=l2_norm,
        linf_norm=linf_norm,
        relative_l2_error=relative_l2_error,
        max_relative_error=max_relative_error,
        undefined_relative_count=undefined_relative_count,
        norm_definition="unweighted_discrete",
    )
