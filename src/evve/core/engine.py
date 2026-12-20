"""Deterministic verification execution engine for EVVE."""

from __future__ import annotations

from evve.contracts.cases import (
    IMPLEMENTED_CATEGORIES,
    VerificationCase,
    VerificationCategory,
)
from evve.contracts.datasets import VerificationDataset
from evve.contracts.evidence import EvidenceRecord
from evve.contracts.results import ResultClassification, VerificationResult
from evve.contracts.tolerances import ComparisonMode, ZeroReferencePolicy
from evve.core.comparison import evaluate_tolerances
from evve.core.metrics import compute_error_metrics
from evve.core.validation import (
    convert_scalar,
    validate_and_align_datasets,
    validate_unit_compatibility,
)
from evve.evidence.hashing import hash_analytical_spec, hash_dataset
from evve.evidence.manifest import build_evidence_record
from evve.evidence.store import EvidenceStore
from evve.exceptions import AlignmentError, EVVEError, UnitMismatchError
from evve.references.registry import DEFAULT_REGISTRY, ReferenceRegistry

EVVE_VERSION = "0.6.0"


def _check_dataset_ordering_policy(
    dataset: VerificationDataset,
    *,
    allow_duplicates: bool,
    require_sorted: bool,
    role: str,
) -> None:
    if not allow_duplicates and len(set(dataset.independent)) != len(dataset.independent):
        raise AlignmentError(
            f"{role} dataset '{dataset.dataset_id}' contains duplicate independent coordinates "
            "and comparison_policy.allow_duplicate_coordinates is False."
        )
    if require_sorted and not dataset.is_sorted:
        raise AlignmentError(
            f"{role} dataset '{dataset.dataset_id}' is not sorted in non-decreasing order "
            "and comparison_policy.require_sorted_coordinates is True."
        )


def verify_case(
    case: VerificationCase,
    *,
    registry: ReferenceRegistry = DEFAULT_REGISTRY,
    evidence_store: EvidenceStore | None = None,
    include_timestamp: bool = True,
    include_environment: bool = True,
    raise_on_error: bool = False,
) -> tuple[VerificationResult, EvidenceRecord]:
    """Execute a verification case deterministically and produce result + evidence.

    Returns:
        Tuple of ``(VerificationResult, EvidenceRecord)``.
    """
    candidate_digest = hash_dataset(case.candidate)
    warnings: list[str] = []

    if case.category not in IMPLEMENTED_CATEGORIES:
        ref_id = (
            case.analytical_reference.reference_id
            if case.analytical_reference is not None
            else (
                case.reference_dataset.dataset_id if case.reference_dataset is not None else "none"
            )
        )
        msg = (
            f"Verification category '{case.category.value}' is reserved and not "
            "implemented in EVVE Phase 1."
        )
        evidence = build_evidence_record(
            evve_version=EVVE_VERSION,
            case=case,
            candidate_digest=candidate_digest,
            reference_id=ref_id,
            reference_digest="unsupported",
            metrics=None,
            classification=ResultClassification.UNSUPPORTED,
            scientific_assumptions=(),
            include_environment=include_environment,
            include_timestamp=include_timestamp,
        )
        result = VerificationResult(
            case_id=case.case_id,
            case_name=case.case_name,
            category=case.category,
            classification=ResultClassification.UNSUPPORTED,
            reference_id=ref_id,
            sample_count=case.candidate.sample_count,
            metrics=None,
            tolerance_policy=case.tolerance_policy,
            comparison_policy=case.comparison_policy,
            warnings=(msg,),
            error_code="EVVE_UNSUPPORTED_VERIFICATION",
            error_message=msg,
            evidence_id=case.case_id,
            evidence_digest=evidence.canonical_digest,
        )
        if evidence_store is not None:
            evidence_store.save(case.case_id, evidence, overwrite=True)
        return result, evidence

    ref_id = "unknown"
    ref_digest = "unknown"
    assumptions: tuple[str, ...] = ()

    try:
        _check_dataset_ordering_policy(
            case.candidate,
            allow_duplicates=case.comparison_policy.allow_duplicate_coordinates,
            require_sorted=case.comparison_policy.require_sorted_coordinates,
            role="candidate",
        )

        if case.category == VerificationCategory.ANALYTICAL_COMPARISON:
            assert case.analytical_reference is not None
            spec = case.analytical_reference
            ref_id = spec.reference_id
            ref_digest = hash_analytical_spec(spec)

            needs_indep_conv = validate_unit_compatibility(
                case.candidate.independent_unit,
                spec.independent_unit,
                allow_conversion=case.comparison_policy.allow_unit_conversion,
                role="independent",
            )
            if needs_indep_conv and case.candidate.coordinate_frame is not None:
                raise UnitMismatchError(
                    "Coordinate-frame-dependent datasets cannot be automatically unit-converted."
                )
            eval_coords = (
                tuple(
                    convert_scalar(x, case.candidate.independent_unit, spec.independent_unit)
                    for x in case.candidate.independent
                )
                if needs_indep_conv
                else case.candidate.independent
            )
            ref_dataset = registry.evaluate_spec(spec, eval_coords)
            reg_meta = registry.inspect(spec.reference_id)
            assumptions = reg_meta.assumptions + spec.assumptions
        else:
            assert case.reference_dataset is not None
            ref_dataset = case.reference_dataset
            ref_id = ref_dataset.dataset_id
            ref_digest = hash_dataset(ref_dataset)
            _check_dataset_ordering_policy(
                ref_dataset,
                allow_duplicates=case.comparison_policy.allow_duplicate_coordinates,
                require_sorted=case.comparison_policy.require_sorted_coordinates,
                role="reference",
            )

        cand_flat, ref_flat = validate_and_align_datasets(
            case.candidate,
            ref_dataset,
            comparison_policy=case.comparison_policy,
            alignment_atol=case.tolerance_policy.alignment_atol,
        )

        metrics = compute_error_metrics(
            cand_flat,
            ref_flat,
            sample_count=case.candidate.sample_count,
            component_count=case.candidate.component_count,
            zero_reference_policy=case.tolerance_policy.zero_reference_policy,
            reference_scale=case.tolerance_policy.reference_scale,
        )

        outcome = evaluate_tolerances(cand_flat, ref_flat, case.tolerance_policy)

        if (
            case.tolerance_policy.mode == ComparisonMode.RELATIVE
            and case.tolerance_policy.zero_reference_policy == ZeroReferencePolicy.SEPARATE
            and metrics.max_relative_error is None
        ):
            classification = ResultClassification.INCONCLUSIVE
            warnings.append(
                "Relative comparison is inconclusive: all reference values are zero "
                "and zero_reference_policy is 'separate'."
            )
        elif outcome.passed:
            classification = ResultClassification.PASS
        else:
            classification = ResultClassification.FAIL

        if metrics.undefined_relative_count > 0:
            warnings.append(
                f"{metrics.undefined_relative_count} sample component(s) have zero reference "
                "value; pointwise relative error is undefined at those entries."
            )

        evidence = build_evidence_record(
            evve_version=EVVE_VERSION,
            case=case,
            candidate_digest=candidate_digest,
            reference_id=ref_id,
            reference_digest=ref_digest,
            metrics=metrics,
            classification=classification,
            scientific_assumptions=assumptions,
            include_environment=include_environment,
            include_timestamp=include_timestamp,
        )
        result = VerificationResult(
            case_id=case.case_id,
            case_name=case.case_name,
            category=case.category,
            classification=classification,
            reference_id=ref_id,
            sample_count=case.candidate.sample_count,
            metrics=metrics,
            tolerance_policy=case.tolerance_policy,
            comparison_policy=case.comparison_policy,
            passed_point_count=outcome.passed_count,
            failed_point_count=outcome.failed_count,
            max_normalized_residual=outcome.max_normalized_residual,
            warnings=tuple(warnings),
            evidence_id=case.case_id,
            evidence_digest=evidence.canonical_digest,
        )
        if evidence_store is not None:
            evidence_store.save(case.case_id, evidence, overwrite=True)
        return result, evidence

    except EVVEError as exc:
        if raise_on_error:
            raise
        evidence = build_evidence_record(
            evve_version=EVVE_VERSION,
            case=case,
            candidate_digest=candidate_digest,
            reference_id=ref_id,
            reference_digest=ref_digest,
            metrics=None,
            classification=ResultClassification.ERROR,
            scientific_assumptions=assumptions,
            include_environment=include_environment,
            include_timestamp=include_timestamp,
        )
        result = VerificationResult(
            case_id=case.case_id,
            case_name=case.case_name,
            category=case.category,
            classification=ResultClassification.ERROR,
            reference_id=ref_id,
            sample_count=case.candidate.sample_count,
            metrics=None,
            tolerance_policy=case.tolerance_policy,
            comparison_policy=case.comparison_policy,
            warnings=tuple(warnings),
            error_code=exc.code,
            error_message=exc.message,
            evidence_id=case.case_id,
            evidence_digest=evidence.canonical_digest,
        )
        if evidence_store is not None:
            evidence_store.save(case.case_id, evidence, overwrite=True)
        return result, evidence
