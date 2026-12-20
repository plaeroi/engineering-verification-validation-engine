"""Model-to-experiment validation comparison engine for EVVE v0.4.0."""

from __future__ import annotations

import math

from evve.contracts.convergence import NumericalAssumption, VerificationWarning
from evve.contracts.evidence import EVIDENCE_SCHEMA_VERSION_V4
from evve.contracts.results import ResultClassification
from evve.contracts.validation import (
    ExperimentalObservation,
    PointwiseValidationMetric,
    SimulationPrediction,
    ValidationCase,
    ValidationMetricSummary,
    ValidationPolicy,
    ValidationResult,
)
from evve.core.uncertainty import combine_uncertainties
from evve.core.validation import convert_scalar, get_unit_spec, validate_unit_compatibility
from evve.evidence.hashing import sha256_canonical
from evve.exceptions import AlignmentError, ContractError, EVVEError


def _check_condition_alignment(
    obs: ExperimentalObservation,
    pred: SimulationPrediction,
    policy: ValidationPolicy,
) -> str | None:
    """Return an alignment failure reason string, or None if conditions align."""
    if obs.sampling_method != pred.sampling_method:
        return (
            f"Sampling method mismatch ({obs.observation_id} vs {pred.prediction_id}): "
            f"{obs.sampling_method.value} vs {pred.sampling_method.value}."
        )
    oc = obs.conditions
    pc = pred.conditions
    if policy.require_same_frame and oc.coordinate_frame != pc.coordinate_frame:
        return (
            f"Coordinate frame mismatch: observation={oc.coordinate_frame!r}, "
            f"prediction={pc.coordinate_frame!r}."
        )
    if (
        oc.configuration_id is not None
        and pc.configuration_id is not None
        and oc.configuration_id != pc.configuration_id
    ):
        return f"Configuration mismatch: {oc.configuration_id!r} vs {pc.configuration_id!r}."
    if (
        oc.operating_regime is not None
        and pc.operating_regime is not None
        and oc.operating_regime != pc.operating_regime
    ):
        return f"Operating regime mismatch: {oc.operating_regime!r} vs {pc.operating_regime!r}."

    o_keys = set(oc.independent_vars.keys())
    p_keys = set(pc.independent_vars.keys())
    if o_keys != p_keys:
        return f"Condition independent_vars mismatch: {sorted(o_keys)} vs {sorted(p_keys)}."

    for key in sorted(o_keys):
        o_val, o_unit = oc.independent_vars[key]
        p_val, p_unit = pc.independent_vars[key]
        needs_conv = validate_unit_compatibility(
            p_unit, o_unit, allow_conversion=policy.allow_unit_conversion, role=f"condition:{key}"
        )
        p_aligned = convert_scalar(p_val, p_unit, o_unit) if needs_conv else p_val
        if abs(p_aligned - o_val) > policy.condition_atol:
            return (
                f"Condition '{key}' mismatch: prediction={p_aligned} vs observation={o_val} "
                f"(|diff| > condition_atol={policy.condition_atol})."
            )
    return None


def _resolve_observation_uncertainty(
    obs: ExperimentalObservation, policy: ValidationPolicy
) -> float | None:
    if obs.standard_uncertainty is not None:
        return obs.standard_uncertainty
    if obs.uncertainty_components:
        budget = combine_uncertainties(
            obs.quantity_name,
            obs.uncertainty_components,
            target_unit=obs.unit,
            allow_unit_conversion=policy.allow_unit_conversion,
        )
        return budget.combined_standard_uncertainty
    return None


def _resolve_prediction_uncertainty(
    pred: SimulationPrediction, target_unit: str, *, scale_factor: float
) -> float | None:
    if pred.numerical_uncertainty is None and pred.model_uncertainty is None:
        return None
    u_num = (pred.numerical_uncertainty or 0.0) * scale_factor
    u_mod = (pred.model_uncertainty or 0.0) * scale_factor
    return math.hypot(u_num, u_mod)


def compare_prediction_to_experiment(
    prediction: SimulationPrediction,
    observation: ExperimentalObservation,
    policy: ValidationPolicy,
) -> tuple[PointwiseValidationMetric, bool | None, list[VerificationWarning]]:
    """Compare a single SimulationPrediction against an ExperimentalObservation.

    Returns:
        ``(PointwiseValidationMetric, pair_passed_or_None_if_inconclusive, warnings)``
    """
    if prediction.quantity_name != observation.quantity_name:
        raise ContractError(
            f"Quantity mismatch: prediction={prediction.quantity_name!r}, "
            f"observation={observation.quantity_name!r}."
        )

    needs_conv = validate_unit_compatibility(
        prediction.unit,
        observation.unit,
        allow_conversion=policy.allow_unit_conversion,
        role="validation_quantity",
    )
    if needs_conv:
        p_spec = get_unit_spec(prediction.unit)
        o_spec = get_unit_spec(observation.unit)
        if p_spec.offset_to_base != 0.0 or o_spec.offset_to_base != 0.0:
            pred_val = convert_scalar(prediction.value, prediction.unit, observation.unit)
            scale_factor = 1.0
        else:
            pred_val = convert_scalar(prediction.value, prediction.unit, observation.unit)
            scale_factor = p_spec.scale_to_base / o_spec.scale_to_base
    else:
        pred_val = prediction.value
        scale_factor = 1.0

    obs_val = observation.value
    d = pred_val - obs_val
    abs_d = abs(d)
    rel_d = (abs_d / abs(obs_val)) if obs_val != 0.0 else None

    warnings: list[VerificationWarning] = []
    u_obs = _resolve_observation_uncertainty(observation, policy)
    u_pred = _resolve_prediction_uncertainty(
        prediction, observation.unit, scale_factor=scale_factor
    )

    u_d: float | None = None
    if policy.require_uncertainty and (u_obs is None or u_pred is None):
        warnings.append(
            VerificationWarning(
                code="EVVE_MISSING_REQUIRED_UNCERTAINTY",
                message=(
                    f"Pair ({prediction.prediction_id}, {observation.observation_id}) is missing "
                    "required uncertainty; cannot evaluate uncertainty-based agreement."
                ),
            )
        )
        metric = PointwiseValidationMetric(
            observation_id=observation.observation_id,
            prediction_id=prediction.prediction_id,
            prediction_value=pred_val,
            observation_value=obs_val,
            discrepancy=d,
            abs_discrepancy=abs_d,
            relative_discrepancy=rel_d,
            combined_uncertainty=None,
            standardized_discrepancy=None,
            unit=observation.unit,
        )
        return metric, None, warnings

    if u_obs is not None and u_pred is not None:
        if policy.prediction_observation_cov is not None:
            cov = policy.prediction_observation_cov
            if abs(cov) > u_pred * u_obs * (1.0 + 1e-12) + 1e-15:
                raise ContractError(
                    f"prediction_observation_cov ({cov}) violates Cauchy-Schwarz bound "
                    f"|cov| <= u_pred * u_obs ({u_pred * u_obs})."
                )
            var_d = (u_pred**2) + (u_obs**2) - 2.0 * cov
            u_d = math.sqrt(max(0.0, var_d))
        else:
            u_d = math.hypot(u_pred, u_obs)
    elif u_obs is not None:
        u_d = u_obs
        warnings.append(
            VerificationWarning(
                code="EVVE_MISSING_PREDICTION_UNCERTAINTY",
                message=(
                    f"Prediction '{prediction.prediction_id}' has no "
                    f"uncertainty; u_d uses observation uncertainty only."
                ),
            )
        )
    elif u_pred is not None:
        u_d = u_pred
        warnings.append(
            VerificationWarning(
                code="EVVE_MISSING_OBSERVATION_UNCERTAINTY",
                message=(
                    f"Observation '{observation.observation_id}' has no "
                    f"uncertainty; u_d uses prediction uncertainty only."
                ),
            )
        )

    z = (d / u_d) if (u_d is not None and u_d > 0.0) else None

    checks: list[bool] = []
    inconclusive = False

    if policy.abs_discrepancy_tol is not None:
        checks.append(abs_d <= policy.abs_discrepancy_tol)

    if policy.rel_discrepancy_tol is not None:
        if rel_d is None:
            if abs_d == 0.0:
                checks.append(True)
            else:
                inconclusive = True
                warnings.append(
                    VerificationWarning(
                        code="EVVE_UNDEFINED_REL_DISCREPANCY",
                        message="Observation is zero; relative discrepancy is undefined.",
                    )
                )
        else:
            checks.append(rel_d <= policy.rel_discrepancy_tol)

    if policy.coverage_factor is not None:
        if u_d is None:
            inconclusive = True
        elif u_d == 0.0:
            checks.append(abs_d == 0.0)
        else:
            checks.append(abs_d <= policy.coverage_factor * u_d)

    if policy.max_standardized_discrepancy is not None:
        if z is None:
            if u_d == 0.0 and abs_d == 0.0:
                checks.append(True)
            else:
                inconclusive = True
        else:
            checks.append(abs(z) <= policy.max_standardized_discrepancy)

    pair_passed: bool | None
    pair_passed = None if inconclusive or not checks else all(checks)

    metric = PointwiseValidationMetric(
        observation_id=observation.observation_id,
        prediction_id=prediction.prediction_id,
        prediction_value=pred_val,
        observation_value=obs_val,
        discrepancy=d,
        abs_discrepancy=abs_d,
        relative_discrepancy=rel_d,
        combined_uncertainty=u_d,
        standardized_discrepancy=z,
        unit=observation.unit,
    )
    return metric, pair_passed, warnings


def validate_experimental_case(case: ValidationCase) -> ValidationResult:
    """Execute model-to-experiment validation case deterministically."""
    qty = case.observations[0].quantity_name
    unit = case.observations[0].unit

    try:
        if len(case.observations) != len(case.predictions):
            raise AlignmentError(
                f"Observation count ({len(case.observations)}) does not match "
                f"prediction count ({len(case.predictions)})."
            )

        all_warnings: list[VerificationWarning] = []
        pointwise: list[PointwiseValidationMetric] = []
        pair_outcomes: list[bool | None] = []

        for obs, pred in zip(case.observations, case.predictions, strict=True):
            align_issue = _check_condition_alignment(obs, pred, case.policy)
            if align_issue is not None:
                payload: dict[str, object] = {
                    "schema_version": EVIDENCE_SCHEMA_VERSION_V4,
                    "case_id": case.case_id,
                    "classification": ResultClassification.INCONCLUSIVE.value,
                    "reason": align_issue,
                }
                return ValidationResult(
                    case_id=case.case_id,
                    case_name=case.case_name,
                    quantity_name=qty,
                    unit=unit,
                    classification=ResultClassification.INCONCLUSIVE,
                    summary=None,
                    pointwise=(),
                    warnings=(
                        VerificationWarning(code="EVVE_CONDITION_MISMATCH", message=align_issue),
                    ),
                    evidence_digest=sha256_canonical(payload),
                )

            metric, passed, p_warns = compare_prediction_to_experiment(pred, obs, case.policy)
            pointwise.append(metric)
            pair_outcomes.append(passed)
            all_warnings.extend(p_warns)

        n = len(pointwise)
        mean_signed = math.fsum(m.discrepancy for m in pointwise) / n
        mean_abs = math.fsum(m.abs_discrepancy for m in pointwise) / n
        rms_d = math.sqrt(math.fsum(m.discrepancy**2 for m in pointwise) / n)
        max_abs = max(m.abs_discrepancy for m in pointwise)
        rels = [m.relative_discrepancy for m in pointwise if m.relative_discrepancy is not None]
        max_rel = max(rels) if rels else None
        zs = [
            abs(m.standardized_discrepancy)
            for m in pointwise
            if m.standardized_discrepancy is not None
        ]
        max_z = max(zs) if zs else None

        summary = ValidationMetricSummary(
            pair_count=n,
            mean_signed_discrepancy=mean_signed,
            mean_abs_discrepancy=mean_abs,
            rms_discrepancy=rms_d,
            max_abs_discrepancy=max_abs,
            max_relative_discrepancy=max_rel,
            max_abs_standardized_discrepancy=max_z,
            unit=unit,
        )

        if any(o is False for o in pair_outcomes):
            classification = ResultClassification.FAIL
        elif any(o is None for o in pair_outcomes):
            classification = ResultClassification.INCONCLUSIVE
        else:
            classification = ResultClassification.PASS

        assumptions = (
            NumericalAssumption(
                assumption_id="discrepancy_sign",
                statement="Discrepancy defined as d = prediction - observation.",
            ),
            NumericalAssumption(
                assumption_id="domain_specific_agreement",
                statement=(
                    "PASS indicates agreement under declared conditions, tolerances, and "
                    "uncertainty assumptions; it does not establish universal model validity."
                ),
            ),
        )

        payload = {
            "schema_version": EVIDENCE_SCHEMA_VERSION_V4,
            "case_id": case.case_id,
            "quantity_name": qty,
            "unit": unit,
            "classification": classification.value,
            "summary": summary.to_dict(),
            "pointwise": [m.to_dict() for m in pointwise],
        }

        return ValidationResult(
            case_id=case.case_id,
            case_name=case.case_name,
            quantity_name=qty,
            unit=unit,
            classification=classification,
            summary=summary,
            pointwise=tuple(pointwise),
            assumptions=assumptions,
            warnings=tuple(all_warnings),
            evidence_digest=sha256_canonical(payload),
        )
    except EVVEError as exc:
        return ValidationResult(
            case_id=case.case_id,
            case_name=case.case_name,
            quantity_name=qty,
            unit=unit,
            classification=ResultClassification.ERROR,
            summary=None,
            pointwise=(),
            error_code=exc.code,
            error_message=exc.message,
        )
