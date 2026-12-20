"""Observed order of accuracy, Richardson extrapolation, and GCI for EVVE v0.2.0."""

from __future__ import annotations

import math

from evve.contracts.convergence import NumericalAssumption, VerificationWarning
from evve.contracts.grid import (
    DEFAULT_THREE_GRID_SAFETY_FACTOR,
    ConvergencePattern,
    GCIResult,
    GridVerificationReport,
    ObservedOrderResult,
    RefinementLevel,
    RefinementStudy,
    RichardsonResult,
)
from evve.contracts.results import ResultClassification
from evve.evidence.hashing import sha256_canonical
from evve.exceptions import (
    AlignmentError,
    ContractError,
    EVVEError,
    UnitMismatchError,
    UnsupportedVerificationError,
)


def _validate_and_order_levels(study: RefinementStudy) -> tuple[RefinementLevel, ...]:
    """Validate study consistency and sort levels strictly from fine to coarse."""
    levels = list(study.levels)
    ref = levels[0]
    for lvl in levels[1:]:
        if lvl.qoi.unit != ref.qoi.unit:
            raise UnitMismatchError(
                f"QoI unit mismatch in study '{study.study_id}': "
                f"{lvl.level_id} ({lvl.qoi.unit!r}) vs {ref.level_id} ({ref.qoi.unit!r})."
            )
        if lvl.qoi.definition != ref.qoi.definition:
            raise ContractError(
                f"QoI definition mismatch in study '{study.study_id}': "
                f"{lvl.level_id} ({lvl.qoi.definition!r}) "
                f"vs {ref.level_id} ({ref.qoi.definition!r})."
            )
        if lvl.mesh.dimension != ref.mesh.dimension:
            raise ContractError(
                f"Mesh dimension mismatch in study '{study.study_id}': "
                f"{lvl.mesh.dimension} vs {ref.mesh.dimension}."
            )
        if (
            ref.mesh.solver_config_id is not None
            and lvl.mesh.solver_config_id is not None
            and lvl.mesh.solver_config_id != ref.mesh.solver_config_id
        ):
            raise ContractError(
                f"Solver configuration mismatch in study '{study.study_id}': "
                f"{lvl.mesh.solver_config_id!r} vs {ref.mesh.solver_config_id!r}."
            )

    ordered = sorted(levels, key=lambda item: item.mesh.effective_spacing())
    for i in range(len(ordered) - 1):
        h_curr = ordered[i].mesh.effective_spacing()
        h_next = ordered[i + 1].mesh.effective_spacing()
        if h_next <= h_curr:
            raise AlignmentError(
                f"Refinement levels must have distinct effective spacings; "
                f"got {h_curr} and {h_next}."
            )
    return tuple(ordered)


def estimate_observed_order(
    f1: float,
    f2: float,
    f3: float,
    h1: float,
    h2: float,
    h3: float,
    *,
    ratio_tol: float = 1e-6,
) -> ObservedOrderResult:
    """Estimate observed order of accuracy for a fine-medium-coarse triplet (h1 < h2 < h3).

    Uses constant-ratio formula ``p = ln((f3 - f2) / (f2 - f1)) / ln(r)`` when
    refinement ratios agree and convergence is strictly monotonic.
    """
    for name, val in (("f1", f1), ("f2", f2), ("f3", f3), ("h1", h1), ("h2", h2), ("h3", h3)):
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(float(val))
        ):
            raise ContractError(f"{name} must be a finite real number.")
    if not (0.0 < h1 < h2 < h3):
        raise ContractError(f"Spacings must satisfy 0 < h1 < h2 < h3; got ({h1}, {h2}, {h3}).")

    r12 = h2 / h1
    r23 = h3 / h2
    if r12 <= 1.0 + 1e-9 or r23 <= 1.0 + 1e-9:
        raise ContractError(
            f"Refinement ratios too close to 1.0 for "
            f"reliable order estimation: r12={r12}, r23={r23}."
        )

    if abs(r12 - r23) > ratio_tol * max(r12, r23):
        raise UnsupportedVerificationError(
            f"Unequal refinement ratios (r12={r12:.6g}, r23={r23:.6g}) are not supported "
            "by the constant-ratio observed-order estimator in EVVE Phase 2.",
            details={"r12": r12, "r23": r23},
        )

    r = 0.5 * (r12 + r23)
    eps21 = f2 - f1
    eps32 = f3 - f2
    scale = max(abs(f1), abs(f2), abs(f3), 1.0)
    tol_zero = 1e-14 * scale

    assumptions = (
        NumericalAssumption(
            assumption_id="asymptotic_expansion",
            statement=(
                "Assumes f(h) = f_exact + C * h^p + higher-order terms in the asymptotic range."
            ),
        ),
        NumericalAssumption(
            assumption_id="constant_refinement_ratio",
            statement=(
                f"Assumes uniform refinement ratio r = {r:.6g} across the three-grid triplet."
            ),
        ),
    )
    warnings: list[VerificationWarning] = []

    if abs(eps21) <= tol_zero or abs(eps32) <= tol_zero:
        warnings.append(
            VerificationWarning(
                code="EVVE_ZERO_OR_ROUNDOFF_DIFFERENCE",
                message=(
                    "Solution differences are zero or roundoff-dominated; order is indeterminate."
                ),
            )
        )
        return ObservedOrderResult(
            observed_order=None,
            pattern=ConvergencePattern.INDETERMINATE,
            refinement_ratio=r,
            r12=r12,
            r23=r23,
            f1=f1,
            f2=f2,
            f3=f3,
            well_conditioned=False,
            assumptions=assumptions,
            warnings=tuple(warnings),
        )

    ratio_diff = eps32 / eps21
    if ratio_diff < 0.0:
        warnings.append(
            VerificationWarning(
                code="EVVE_OSCILLATORY_CONVERGENCE",
                message=(
                    "Oscillatory convergence detected ((f3 - f2)/(f2 "
                    "- f1) < 0); constant-ratio p is undefined."
                ),
            )
        )
        return ObservedOrderResult(
            observed_order=None,
            pattern=ConvergencePattern.OSCILLATORY,
            refinement_ratio=r,
            r12=r12,
            r23=r23,
            f1=f1,
            f2=f2,
            f3=f3,
            well_conditioned=False,
            assumptions=assumptions,
            warnings=tuple(warnings),
        )

    if ratio_diff <= 1.0:
        warnings.append(
            VerificationWarning(
                code="EVVE_APPARENT_DIVERGENCE",
                message="Apparent divergence or non-asymptotic behavior (|(f3-f2)/(f2-f1)| <= 1).",
            )
        )
        return ObservedOrderResult(
            observed_order=None,
            pattern=ConvergencePattern.DIVERGENT,
            refinement_ratio=r,
            r12=r12,
            r23=r23,
            f1=f1,
            f2=f2,
            f3=f3,
            well_conditioned=False,
            assumptions=assumptions,
            warnings=tuple(warnings),
        )

    p = math.log(ratio_diff) / math.log(r)
    if not math.isfinite(p) or p <= 0.0:
        raise ContractError(f"Computed non-finite or non-positive observed order: {p!r}.")

    return ObservedOrderResult(
        observed_order=p,
        pattern=ConvergencePattern.MONOTONIC,
        refinement_ratio=r,
        r12=r12,
        r23=r23,
        f1=f1,
        f2=f2,
        f3=f3,
        well_conditioned=True,
        assumptions=assumptions,
        warnings=tuple(warnings),
    )


def estimate_unequal_ratio_order(
    f1: float,
    f2: float,
    f3: float,
    h1: float,
    h2: float,
    h3: float,
    *,
    p_min: float = 1e-6,
    p_max: float = 50.0,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> ObservedOrderResult:
    """Safeguarded bracketed bisection solver for unequal-ratio observed order.

    Solves ``(r23^p - 1) / (1 - r12^(-p)) = (f3 - f2) / (f2 - f1)`` for ``p > 0``.
    """
    for name, val in (("f1", f1), ("f2", f2), ("f3", f3), ("h1", h1), ("h2", h2), ("h3", h3)):
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(float(val))
        ):
            raise ContractError(f"{name} must be a finite real number.")
    if not (0.0 < h1 < h2 < h3):
        raise ContractError(f"Spacings must satisfy 0 < h1 < h2 < h3; got ({h1}, {h2}, {h3}).")

    r12 = h2 / h1
    r23 = h3 / h2
    if r12 <= 1.0 + 1e-9 or r23 <= 1.0 + 1e-9:
        raise ContractError(f"Refinement ratios too close to 1.0: r12={r12}, r23={r23}.")

    eps21 = f2 - f1
    eps32 = f3 - f2
    scale = max(abs(f1), abs(f2), abs(f3), 1.0)
    tol_zero = 1e-14 * scale

    assumptions = (
        NumericalAssumption(
            assumption_id="asymptotic_expansion",
            statement=(
                "Assumes f(h) = f_exact + C * h^p + higher-order terms in the asymptotic range."
            ),
        ),
        NumericalAssumption(
            assumption_id="unequal_ratio_bisection",
            statement=(
                f"Solved via safeguarded bisection on [{p_min}, "
                f"{p_max}] (tol={tol}, max_iter={max_iter})."
            ),
        ),
    )

    if abs(eps21) <= tol_zero or abs(eps32) <= tol_zero:
        return ObservedOrderResult(
            observed_order=None,
            pattern=ConvergencePattern.INDETERMINATE,
            refinement_ratio=r12,
            r12=r12,
            r23=r23,
            f1=f1,
            f2=f2,
            f3=f3,
            well_conditioned=False,
            assumptions=assumptions,
            warnings=(
                VerificationWarning(
                    code="EVVE_ZERO_OR_ROUNDOFF_DIFFERENCE",
                    message="Solution differences are zero or roundoff-dominated.",
                ),
            ),
        )

    ratio_diff = eps32 / eps21
    if ratio_diff < 0.0:
        return ObservedOrderResult(
            observed_order=None,
            pattern=ConvergencePattern.OSCILLATORY,
            refinement_ratio=r12,
            r12=r12,
            r23=r23,
            f1=f1,
            f2=f2,
            f3=f3,
            well_conditioned=False,
            assumptions=assumptions,
            warnings=(
                VerificationWarning(
                    code="EVVE_OSCILLATORY_CONVERGENCE",
                    message="Oscillatory convergence detected; positive order is undefined.",
                ),
            ),
        )

    ln_r12 = math.log(r12)
    ln_r23 = math.log(r23)
    min_ratio_limit = ln_r23 / ln_r12
    if ratio_diff <= min_ratio_limit:
        return ObservedOrderResult(
            observed_order=None,
            pattern=ConvergencePattern.DIVERGENT,
            refinement_ratio=r12,
            r12=r12,
            r23=r23,
            f1=f1,
            f2=f2,
            f3=f3,
            well_conditioned=False,
            assumptions=assumptions,
            warnings=(
                VerificationWarning(
                    code="EVVE_NO_POSITIVE_ORDER_ROOT",
                    message=(
                        f"Difference ratio {ratio_diff:.6g} <= "
                        f"ln(r23)/ln(r12)={min_ratio_limit:.6g}; "
                        "no positive order root exists."
                    ),
                ),
            ),
        )

    def _g(p: float) -> float:
        num = math.expm1(p * ln_r23)
        den = -math.expm1(-p * ln_r12)
        return (num / den) - ratio_diff

    lo = p_min
    hi = p_max
    try:
        g_lo = _g(lo)
        g_hi = _g(hi)
    except OverflowError as exc:
        raise ContractError("Overflow evaluating unequal-ratio order bracket.") from exc

    if g_lo >= 0.0 or g_hi <= 0.0:
        return ObservedOrderResult(
            observed_order=None,
            pattern=ConvergencePattern.INDETERMINATE,
            refinement_ratio=r12,
            r12=r12,
            r23=r23,
            f1=f1,
            f2=f2,
            f3=f3,
            well_conditioned=False,
            assumptions=assumptions,
            warnings=(
                VerificationWarning(
                    code="EVVE_ORDER_OUT_OF_BRACKET",
                    message=f"Positive order root not bracketed in [{p_min}, {p_max}].",
                ),
            ),
        )

    mid = 0.5 * (lo + hi)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if (hi - lo) <= tol * max(1.0, mid):
            break
        g_mid = _g(mid)
        if g_mid == 0.0:
            break
        if g_mid < 0.0:
            lo = mid
        else:
            hi = mid

    return ObservedOrderResult(
        observed_order=mid,
        pattern=ConvergencePattern.MONOTONIC,
        refinement_ratio=r12,
        r12=r12,
        r23=r23,
        f1=f1,
        f2=f2,
        f3=f3,
        well_conditioned=True,
        assumptions=assumptions,
    )


def richardson_extrapolate(
    f1: float,
    f2: float,
    r: float,
    order: float,
    *,
    unit: str = "1",
    order_source: str = "observed",
    f3: float | None = None,
) -> RichardsonResult:
    """Compute Richardson extrapolation ``f_ext = f1 + (f1 - f2) / (r^p - 1)``."""
    if not math.isfinite(r) or r <= 1.0:
        raise ContractError(f"Refinement ratio r must be > 1.0, got {r!r}.")
    if not math.isfinite(order) or order <= 0.0:
        raise ContractError(f"Order p must be finite and > 0.0, got {order!r}.")

    try:
        denom = (r**order) - 1.0
    except OverflowError as exc:
        raise ContractError("Overflow computing r^p - 1 in Richardson extrapolation.") from exc

    if not math.isfinite(denom) or abs(denom) <= 1e-12:
        raise ContractError(
            f"Singular or near-singular Richardson denominator r^p - 1 = {denom!r}."
        )

    est_error = (f1 - f2) / denom
    f_ext = f1 + est_error
    if not math.isfinite(f_ext):
        raise ContractError("Richardson extrapolation produced non-finite value.")

    rel_err = abs(est_error / f1) if f1 != 0.0 else None
    warnings: list[VerificationWarning] = []
    if rel_err is None:
        warnings.append(
            VerificationWarning(
                code="EVVE_ZERO_FINE_VALUE",
                message=(
                    "Fine-grid value f1 == 0; relative estimated discretization error is undefined."
                ),
            )
        )
    if order_source == "assumed":
        warnings.append(
            VerificationWarning(
                code="EVVE_ASSUMED_ORDER_USED",
                message=(
                    "Extrapolation used a user-specified "
                    "assumed order rather than an observed order."
                ),
            )
        )

    assumptions = (
        NumericalAssumption(
            assumption_id="richardson_not_physical_truth",
            statement=(
                "Richardson extrapolation estimates the continuum discrete limit under the "
                "assumed order; it does not establish physical validation."
            ),
        ),
    )

    return RichardsonResult(
        fine_value=f1,
        medium_value=f2,
        coarse_value=f3,
        order_used=order,
        order_source=order_source,
        refinement_ratio=r,
        extrapolated_value=f_ext,
        estimated_fine_error=est_error,
        estimated_fine_relative_error=rel_err,
        unit=unit,
        assumptions=assumptions,
        warnings=tuple(warnings),
    )


def calculate_gci(
    f1: float,
    f2: float,
    r: float,
    order: float,
    *,
    safety_factor: float | None = None,
    f3: float | None = None,
    unit: str = "1",
    order_source: str = "observed",
    three_grid_observed: bool = False,
) -> GCIResult:
    """Compute Grid Convergence Index (GCI) for fine/medium and optional medium/coarse pairs."""
    if not math.isfinite(r) or r <= 1.0:
        raise ContractError(f"Refinement ratio r must be > 1.0, got {r!r}.")
    if not math.isfinite(order) or order <= 0.0:
        raise ContractError(f"Order p must be finite and > 0.0, got {order!r}.")

    if safety_factor is None:
        if three_grid_observed and order_source == "observed":
            fs = DEFAULT_THREE_GRID_SAFETY_FACTOR
            fs_policy = "default_three_grid_observed_1.25"
        else:
            raise ContractError(
                "Explicit safety_factor is required when order is not observed from a "
                "three-grid study."
            )
    else:
        if not math.isfinite(safety_factor) or safety_factor < 1.0:
            raise ContractError(f"safety_factor must be >= 1.0, got {safety_factor!r}.")
        fs = float(safety_factor)
        fs_policy = "user_specified"

    denom = (r**order) - 1.0
    if not math.isfinite(denom) or abs(denom) <= 1e-12:
        raise ContractError(f"Singular GCI denominator r^p - 1 = {denom!r}.")

    gci_12_abs = fs * abs(f1 - f2) / denom
    gci_12_rel = (gci_12_abs / abs(f1)) if f1 != 0.0 else None

    gci_23_abs: float | None = None
    gci_23_rel: float | None = None
    asymp_ratio: float | None = None

    warnings: list[VerificationWarning] = []
    if f3 is not None:
        gci_23_abs = fs * abs(f2 - f3) / denom
        gci_23_rel = (gci_23_abs / abs(f2)) if f2 != 0.0 else None
        scale_gci = max(abs(f1), abs(f2), 1.0)
        if gci_12_abs > 1e-15 * scale_gci:
            asymp_ratio = gci_23_abs / ((r**order) * gci_12_abs)
        else:
            warnings.append(
                VerificationWarning(
                    code="EVVE_UNDEFINED_ASYMPTOTIC_INDICATOR",
                    message=(
                        "GCI_12_abs is zero or near roundoff; asymptotic-range indicator "
                        "A_abs is undefined."
                    ),
                )
            )

    if gci_12_rel is None or (f3 is not None and gci_23_rel is None):
        warnings.append(
            VerificationWarning(
                code="EVVE_ZERO_GCI_NORMALIZATION",
                message=(
                    "Zero QoI value encountered; relative GCI "
                    "is omitted and absolute GCI is reported."
                ),
            )
        )

    assumptions = (
        NumericalAssumption(
            assumption_id="gci_scope",
            statement=(
                "GCI estimates discretization uncertainty under asymptotic assumptions; it is not "
                "a statistically calibrated confidence interval "
                "and does not prove physical validation."
            ),
        ),
        NumericalAssumption(
            assumption_id="iterative_error_negligible",
            statement=(
                "Assumes iterative solver errors are negligible relative to discretization errors."
            ),
        ),
    )

    return GCIResult(
        safety_factor=fs,
        safety_factor_policy=fs_policy,
        refinement_ratio=r,
        order_used=order,
        order_source=order_source,
        gci_12_relative=gci_12_rel,
        gci_23_relative=gci_23_rel,
        gci_12_absolute=gci_12_abs,
        gci_23_absolute=gci_23_abs,
        asymptotic_range_ratio=asymp_ratio,
        unit=unit,
        assumptions=assumptions,
        warnings=tuple(warnings),
    )


def verify_refinement_study(study: RefinementStudy) -> GridVerificationReport:
    """Execute full grid refinement verification (observed order, Richardson, GCI)."""
    try:
        ordered = _validate_and_order_levels(study)
        mesh_ids = tuple(lvl.mesh.mesh_id for lvl in ordered)
        spacings = tuple(lvl.mesh.effective_spacing() for lvl in ordered)
        values = tuple(lvl.qoi.value for lvl in ordered)
        unit = ordered[0].qoi.unit

        if len(ordered) < 3:
            msg = (
                f"Refinement study '{study.study_id}' has {len(ordered)} level(s); "
                "at least 3 levels are required for three-grid observed-order verification."
            )
            payload: dict[str, object] = {
                "study_id": study.study_id,
                "classification": "INCONCLUSIVE",
                "spacings": list(spacings),
            }
            return GridVerificationReport(
                study_id=study.study_id,
                classification=ResultClassification.INCONCLUSIVE,
                level_count=len(ordered),
                ordered_mesh_ids=mesh_ids,
                ordered_spacings=spacings,
                ordered_values=values,
                unit=unit,
                observed_order=None,
                richardson=None,
                gci=None,
                warnings=(VerificationWarning(code="EVVE_INSUFFICIENT_LEVELS", message=msg),),
                evidence_digest=sha256_canonical(payload),
            )

        # Finest 3 levels (1=fine, 2=medium, 3=coarse)
        f1, f2, f3 = values[0], values[1], values[2]
        h1, h2, h3 = spacings[0], spacings[1], spacings[2]

        r12_check = h2 / h1
        r23_check = h3 / h2
        is_unequal = abs(r12_check - r23_check) > study.refinement_ratio_tol * max(
            r12_check, r23_check
        )

        if is_unequal and study.allow_unequal_ratios:
            obs = estimate_unequal_ratio_order(f1, f2, f3, h1, h2, h3)
        else:
            obs = estimate_observed_order(
                f1, f2, f3, h1, h2, h3, ratio_tol=study.refinement_ratio_tol
            )

        if obs.observed_order is not None:
            order_used = obs.observed_order
            order_source = "observed"
            three_grid_obs = True
        elif study.assumed_order is not None and obs.pattern != ConvergencePattern.DIVERGENT:
            order_used = study.assumed_order
            order_source = "assumed"
            three_grid_obs = False
        else:
            classification = (
                ResultClassification.FAIL
                if obs.pattern == ConvergencePattern.DIVERGENT
                else ResultClassification.INCONCLUSIVE
            )
            payload = {
                "study_id": study.study_id,
                "classification": classification.value,
                "observed_order": obs.to_dict(),
            }
            return GridVerificationReport(
                study_id=study.study_id,
                classification=classification,
                level_count=len(ordered),
                ordered_mesh_ids=mesh_ids,
                ordered_spacings=spacings,
                ordered_values=values,
                unit=unit,
                observed_order=obs,
                richardson=None,
                gci=None,
                assumptions=obs.assumptions,
                warnings=obs.warnings,
                evidence_digest=sha256_canonical(payload),
            )

        assert obs.refinement_ratio is not None
        rich = richardson_extrapolate(
            f1,
            f2,
            obs.refinement_ratio,
            order_used,
            unit=unit,
            order_source=order_source,
            f3=f3,
        )
        if is_unequal:
            gci = None
            gci_warn = (
                VerificationWarning(
                    code="EVVE_UNEQUAL_RATIO_GCI_UNSUPPORTED",
                    message=(
                        "Generalized GCI is unsupported for unequal refinement ratios; "
                        "observed order and Richardson extrapolation are reported."
                    ),
                ),
            )
            all_assumptions = obs.assumptions + rich.assumptions
            all_warnings = obs.warnings + rich.warnings + gci_warn
        else:
            gci = calculate_gci(
                f1,
                f2,
                obs.refinement_ratio,
                order_used,
                safety_factor=study.safety_factor,
                f3=f3,
                unit=unit,
                order_source=order_source,
                three_grid_observed=three_grid_obs,
            )
            all_assumptions = obs.assumptions + rich.assumptions + gci.assumptions
            all_warnings = obs.warnings + rich.warnings + gci.warnings
        classification = ResultClassification.PASS
        payload = {
            "study_id": study.study_id,
            "classification": classification.value,
            "ordered_mesh_ids": list(mesh_ids),
            "ordered_spacings": list(spacings),
            "ordered_values": list(values),
            "observed_order": obs.to_dict(),
            "richardson": rich.to_dict(),
            "gci": gci.to_dict() if gci is not None else None,
        }
        return GridVerificationReport(
            study_id=study.study_id,
            classification=classification,
            level_count=len(ordered),
            ordered_mesh_ids=mesh_ids,
            ordered_spacings=spacings,
            ordered_values=values,
            unit=unit,
            observed_order=obs,
            richardson=rich,
            gci=gci,
            assumptions=all_assumptions,
            warnings=all_warnings,
            evidence_digest=sha256_canonical(payload),
        )
    except UnsupportedVerificationError as exc:
        return GridVerificationReport(
            study_id=study.study_id,
            classification=ResultClassification.UNSUPPORTED,
            level_count=len(study.levels),
            ordered_mesh_ids=tuple(lvl.mesh.mesh_id for lvl in study.levels),
            ordered_spacings=tuple(lvl.mesh.effective_spacing() for lvl in study.levels),
            ordered_values=tuple(lvl.qoi.value for lvl in study.levels),
            unit=study.levels[0].qoi.unit,
            observed_order=None,
            richardson=None,
            gci=None,
            error_code=exc.code,
            error_message=exc.message,
        )
    except EVVEError as exc:
        return GridVerificationReport(
            study_id=study.study_id,
            classification=ResultClassification.ERROR,
            level_count=len(study.levels),
            ordered_mesh_ids=tuple(lvl.mesh.mesh_id for lvl in study.levels),
            ordered_spacings=tuple(lvl.mesh.effective_spacing() for lvl in study.levels),
            ordered_values=tuple(lvl.qoi.value for lvl in study.levels),
            unit=study.levels[0].qoi.unit,
            observed_order=None,
            richardson=None,
            gci=None,
            error_code=exc.code,
            error_message=exc.message,
        )
