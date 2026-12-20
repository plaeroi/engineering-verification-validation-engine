"""Deterministic analytical reference functions for EVVE Phase 1.

No user-supplied expression strings are evaluated. All references are
explicitly implemented, domain-validated Python functions.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from evve.contracts.references import AnalyticalReferenceMetadata
from evve.exceptions import ContractError, UnsupportedDomainError

ReferenceEvaluator = Callable[[tuple[float, ...], Mapping[str, float]], tuple[float, ...]]


@dataclass(frozen=True, slots=True)
class RegisteredReference:
    """Registered analytical reference entry combining metadata, validation, and evaluator."""

    metadata: AnalyticalReferenceMetadata
    validate_parameters: Callable[[Mapping[str, float]], None]
    validate_domain: Callable[[tuple[float, ...], float | None, float | None], None]
    evaluate: ReferenceEvaluator


def _require_exact_params(
    params: Mapping[str, float],
    required: tuple[str, ...],
    ref_id: str,
) -> None:
    provided = set(params.keys())
    expected = set(required)
    missing = sorted(expected - provided)
    extra = sorted(provided - expected)
    if missing or extra:
        raise ContractError(
            f"Parameter mismatch for reference '{ref_id}': missing={missing}, unexpected={extra}.",
            details={"reference_id": ref_id, "missing": missing, "unexpected": extra},
        )
    for k, v in params.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ContractError(
                f"Parameter '{k}' for reference '{ref_id}' must be a finite number.",
                details={"reference_id": ref_id, "parameter": k},
            )


def _check_explicit_bounds(
    coords: tuple[float, ...],
    domain_min: float | None,
    domain_max: float | None,
    ref_id: str,
) -> None:
    for idx, x in enumerate(coords):
        if domain_min is not None and x < domain_min:
            raise UnsupportedDomainError(
                f"Coordinate {x} at index {idx} is below domain_min={domain_min} "
                f"for reference '{ref_id}'.",
                details={"reference_id": ref_id, "index": idx, "coordinate": x},
            )
        if domain_max is not None and x > domain_max:
            raise UnsupportedDomainError(
                f"Coordinate {x} at index {idx} exceeds domain_max={domain_max} "
                f"for reference '{ref_id}'.",
                details={"reference_id": ref_id, "index": idx, "coordinate": x},
            )


def _eval_constant(coords: tuple[float, ...], params: Mapping[str, float]) -> tuple[float, ...]:
    c = float(params["C"])
    return tuple(c for _ in coords)


def _eval_linear(coords: tuple[float, ...], params: Mapping[str, float]) -> tuple[float, ...]:
    a = float(params["a"])
    b = float(params["b"])
    results: list[float] = []
    for idx, x in enumerate(coords):
        val = a * x + b
        if not math.isfinite(val):
            raise UnsupportedDomainError(f"Non-finite linear evaluation at index {idx} (x={x}).")
        results.append(val)
    return tuple(results)


def _eval_quadratic(coords: tuple[float, ...], params: Mapping[str, float]) -> tuple[float, ...]:
    a = float(params["a"])
    b = float(params["b"])
    c = float(params["c"])
    results: list[float] = []
    for idx, x in enumerate(coords):
        # Horner's form for numerical stability
        val = (a * x + b) * x + c
        if not math.isfinite(val):
            raise UnsupportedDomainError(f"Non-finite quadratic evaluation at index {idx} (x={x}).")
        results.append(val)
    return tuple(results)


def _validate_exp_decay_params(params: Mapping[str, float]) -> None:
    _require_exact_params(params, ("A", "k"), "exponential_decay")
    if float(params["k"]) < 0.0:
        raise UnsupportedDomainError(
            "exponential_decay requires decay rate k >= 0.0 (use a growth model otherwise).",
            details={"parameter": "k", "value": params["k"]},
        )


def _validate_exp_decay_domain(
    coords: tuple[float, ...], domain_min: float | None, domain_max: float | None
) -> None:
    effective_min = 0.0 if domain_min is None else max(0.0, domain_min)
    _check_explicit_bounds(coords, effective_min, domain_max, "exponential_decay")


def _eval_exp_decay(coords: tuple[float, ...], params: Mapping[str, float]) -> tuple[float, ...]:
    amp = float(params["A"])
    k = float(params["k"])
    results: list[float] = []
    for idx, t in enumerate(coords):
        try:
            val = amp * math.exp(-k * t)
        except OverflowError as exc:
            raise UnsupportedDomainError(
                f"Overflow evaluating exponential_decay at index {idx} (t={t})."
            ) from exc
        if not math.isfinite(val):
            raise UnsupportedDomainError(
                f"Non-finite exponential_decay evaluation at index {idx} (t={t})."
            )
        results.append(val)
    return tuple(results)


def _validate_harmonic_params(params: Mapping[str, float]) -> None:
    _require_exact_params(params, ("A", "omega", "phi"), "harmonic_oscillator")
    if float(params["omega"]) < 0.0:
        raise UnsupportedDomainError(
            "harmonic_oscillator requires angular frequency omega >= 0.0.",
            details={"parameter": "omega", "value": params["omega"]},
        )


def _eval_harmonic(coords: tuple[float, ...], params: Mapping[str, float]) -> tuple[float, ...]:
    amp = float(params["A"])
    omega = float(params["omega"])
    phi = float(params["phi"])
    results: list[float] = []
    for idx, t in enumerate(coords):
        val = amp * math.cos(omega * t + phi)
        if not math.isfinite(val):
            raise UnsupportedDomainError(
                f"Non-finite harmonic_oscillator evaluation at index {idx} (t={t})."
            )
        results.append(val)
    return tuple(results)


BUILTIN_REFERENCES: tuple[RegisteredReference, ...] = (
    RegisteredReference(
        metadata=AnalyticalReferenceMetadata(
            reference_id="constant",
            model_id="algebraic.constant.v1",
            expression="f(x) = C",
            parameters=("C",),
            assumptions=(
                "Scalar constant field independent of coordinate x.",
                "Does not by itself validate physical conservation or model accuracy.",
            ),
            domain_description="All finite real x (optionally bounded by domain_min/domain_max).",
            output_semantics="Scalar constant value C at each coordinate.",
            unit_policy="Output unit must match declared output_unit; no implicit conversion.",
            provenance="Elementary algebraic identity f(x) = C.",
        ),
        validate_parameters=lambda p: _require_exact_params(p, ("C",), "constant"),
        validate_domain=lambda c, dmin, dmax: _check_explicit_bounds(c, dmin, dmax, "constant"),
        evaluate=_eval_constant,
    ),
    RegisteredReference(
        metadata=AnalyticalReferenceMetadata(
            reference_id="linear",
            model_id="algebraic.linear.v1",
            expression="f(x) = a * x + b",
            parameters=("a", "b"),
            assumptions=(
                "Exact affine/linear relation in 1D.",
                "Evaluated in IEEE-754 double precision.",
            ),
            domain_description="All finite real x yielding finite f(x).",
            output_semantics="Scalar linear response f(x).",
            unit_policy="Units of a*x and b must be consistent with declared output_unit.",
            provenance="Elementary linear polynomial.",
        ),
        validate_parameters=lambda p: _require_exact_params(p, ("a", "b"), "linear"),
        validate_domain=lambda c, dmin, dmax: _check_explicit_bounds(c, dmin, dmax, "linear"),
        evaluate=_eval_linear,
    ),
    RegisteredReference(
        metadata=AnalyticalReferenceMetadata(
            reference_id="quadratic",
            model_id="algebraic.quadratic.v1",
            expression="f(x) = a * x^2 + b * x + c",
            parameters=("a", "b", "c"),
            assumptions=(
                "Exact degree-2 polynomial evaluated via Horner's rule.",
                "Evaluated in IEEE-754 double precision.",
            ),
            domain_description="All finite real x yielding finite f(x).",
            output_semantics="Scalar quadratic response f(x).",
            unit_policy="Polynomial coefficients must match declared independent/output units.",
            provenance="Elementary quadratic polynomial.",
        ),
        validate_parameters=lambda p: _require_exact_params(p, ("a", "b", "c"), "quadratic"),
        validate_domain=lambda c, dmin, dmax: _check_explicit_bounds(c, dmin, dmax, "quadratic"),
        evaluate=_eval_quadratic,
    ),
    RegisteredReference(
        metadata=AnalyticalReferenceMetadata(
            reference_id="exponential_decay",
            model_id="ode.first_order_decay.v1",
            expression="f(t) = A * exp(-k * t)",
            parameters=("A", "k"),
            assumptions=(
                "First-order linear homogeneous decay df/dt = -k*f with f(0) = A.",
                "Decay rate k >= 0.",
                "Domain restricted to t >= 0 unless tighter domain_min is specified.",
            ),
            domain_description="t >= 0 (real finite time coordinates).",
            output_semantics="Decaying scalar amplitude f(t).",
            unit_policy="k*t must be dimensionless; A carries output_unit.",
            provenance="Closed-form solution to df/dt + k*f = 0, f(0) = A.",
        ),
        validate_parameters=_validate_exp_decay_params,
        validate_domain=_validate_exp_decay_domain,
        evaluate=_eval_exp_decay,
    ),
    RegisteredReference(
        metadata=AnalyticalReferenceMetadata(
            reference_id="harmonic_oscillator",
            model_id="ode.undamped_harmonic_oscillator.v1",
            expression="x(t) = A * cos(omega * t + phi)",
            parameters=("A", "omega", "phi"),
            assumptions=(
                "Reference trajectory under the idealized undamped harmonic oscillator "
                "d^2x/dt^2 + omega^2 * x = 0; NOT a general damped oscillator solution.",
                "Angular frequency omega >= 0.",
                "Phase phi in radians.",
            ),
            domain_description="Finite real t (optionally bounded by domain_min/domain_max).",
            output_semantics="Idealized undamped displacement x(t).",
            unit_policy="omega*t + phi in radians; A carries output_unit.",
            provenance="Closed-form solution to idealized undamped harmonic oscillator ODE.",
        ),
        validate_parameters=_validate_harmonic_params,
        validate_domain=lambda c, dmin, dmax: _check_explicit_bounds(
            c, dmin, dmax, "harmonic_oscillator"
        ),
        evaluate=_eval_harmonic,
    ),
)
