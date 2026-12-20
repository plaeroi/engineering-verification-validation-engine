"""Verification engine integration tests covering all 5 classifications (Gate H.34)."""

from __future__ import annotations

import pytest

from evve.contracts import (
    AnalyticalReferenceSpec,
    ComparisonMode,
    ComparisonPolicy,
    ResultClassification,
    TolerancePolicy,
    VerificationCase,
    VerificationCategory,
    VerificationDataset,
    ZeroReferencePolicy,
)
from evve.core.engine import verify_case
from evve.evidence.manifest import verify_evidence_dict
from evve.exceptions import EVVEError


@pytest.mark.parametrize(
    ("candidate", "reference"),
    [([1e308, 1e308], [0.0, 0.0]), ([-1e308], [1e308]), ([1.0], [1e-320])],
)
def test_unrepresentable_metrics_return_error_evidence(
    candidate: list[float], reference: list[float]
) -> None:
    coordinates = [float(i) for i in range(len(candidate))]
    case = VerificationCase(
        case_id="overflow",
        case_name="Finite inputs with unrepresentable metrics",
        category=VerificationCategory.REFERENCE_DATA_COMPARISON,
        candidate=_make_dataset(candidate, indep=coordinates),
        reference_dataset=_make_dataset(reference, indep=coordinates),
    )
    result, evidence = verify_case(case)
    assert result.classification == ResultClassification.ERROR
    assert result.error_code == "EVVE_NUMERICAL_RANGE_ERROR"
    assert result.metrics is None
    assert verify_evidence_dict(evidence.to_dict()).canonical_digest == evidence.canonical_digest
    with pytest.raises(EVVEError, match="representable"):
        verify_case(case, raise_on_error=True)


def _make_dataset(
    dep: list[float],
    *,
    indep: list[float] | None = None,
    indep_unit: str = "s",
    dep_unit: str = "m",
    frame: str | None = None,
) -> VerificationDataset:
    return VerificationDataset(
        dataset_id="cand-1",
        independent=tuple(indep if indep is not None else [0.0, 1.0, 2.0]),
        dependent=tuple(dep),
        independent_unit=indep_unit,
        dependent_unit=dep_unit,
        coordinate_frame=frame,
    )


def test_engine_pass_and_fail_analytical() -> None:
    case_pass = VerificationCase(
        case_id="case-pass",
        case_name="Pass Linear",
        category=VerificationCategory.ANALYTICAL_COMPARISON,
        candidate=_make_dataset([1.0, 3.0, 5.0]),
        analytical_reference=AnalyticalReferenceSpec(
            reference_id="linear",
            parameters={"a": 2.0, "b": 1.0},
            independent_unit="s",
            output_unit="m",
        ),
        tolerance_policy=TolerancePolicy(mode=ComparisonMode.EXACT),
    )
    res_pass, ev_pass = verify_case(case_pass)
    assert res_pass.classification == ResultClassification.PASS
    assert res_pass.metrics is not None
    assert res_pass.metrics.max_abs_error == 0.0
    assert ev_pass.canonical_digest is not None

    case_fail = VerificationCase(
        case_id="case-fail",
        case_name="Fail Linear",
        category=VerificationCategory.ANALYTICAL_COMPARISON,
        candidate=_make_dataset([1.0, 3.5, 5.0]),
        analytical_reference=AnalyticalReferenceSpec(
            reference_id="linear",
            parameters={"a": 2.0, "b": 1.0},
            independent_unit="s",
            output_unit="m",
        ),
        tolerance_policy=TolerancePolicy(mode=ComparisonMode.ABSOLUTE, atol=0.1),
    )
    res_fail, _ = verify_case(case_fail)
    assert res_fail.classification == ResultClassification.FAIL
    assert res_fail.failed_point_count == 1


def test_engine_inconclusive_all_zero_relative_separate() -> None:
    case_inc = VerificationCase(
        case_id="case-inc",
        case_name="Inconclusive Zero Ref",
        category=VerificationCategory.ANALYTICAL_COMPARISON,
        candidate=_make_dataset([0.0, 0.0, 0.0]),
        analytical_reference=AnalyticalReferenceSpec(
            reference_id="constant",
            parameters={"C": 0.0},
            independent_unit="s",
            output_unit="m",
        ),
        tolerance_policy=TolerancePolicy(
            mode=ComparisonMode.RELATIVE,
            rtol=1e-3,
            zero_reference_policy=ZeroReferencePolicy.SEPARATE,
        ),
    )
    res, _ = verify_case(case_inc)
    assert res.classification == ResultClassification.INCONCLUSIVE
    assert res.warnings


@pytest.mark.parametrize(
    "category",
    [
        VerificationCategory.GRID_CONVERGENCE,
        VerificationCategory.CONSERVATION,
        VerificationCategory.EXPERIMENTAL_VALIDATION,
        VerificationCategory.UNCERTAINTY_QUANTIFICATION,
    ],
)
def test_engine_unsupported_reserved_categories(category: VerificationCategory) -> None:
    case_unsup = VerificationCase(
        case_id=f"case-{category.value}",
        case_name="Reserved Category",
        category=category,
        candidate=_make_dataset([1.0, 2.0, 3.0]),
        tolerance_policy=TolerancePolicy(mode=ComparisonMode.EXACT),
    )
    res, _ = verify_case(case_unsup)
    assert res.classification == ResultClassification.UNSUPPORTED
    assert res.error_code == "EVVE_UNSUPPORTED_VERIFICATION"


def test_engine_error_on_unit_and_alignment_failures() -> None:
    case_unit_err = VerificationCase(
        case_id="case-unit-err",
        case_name="Unit Mismatch",
        category=VerificationCategory.ANALYTICAL_COMPARISON,
        candidate=_make_dataset([1.0, 2.0, 3.0], dep_unit="mm"),
        analytical_reference=AnalyticalReferenceSpec(
            reference_id="constant",
            parameters={"C": 1.0},
            independent_unit="s",
            output_unit="m",
        ),
        tolerance_policy=TolerancePolicy(mode=ComparisonMode.EXACT),
    )
    res_err, _ = verify_case(case_unit_err)
    assert res_err.classification == ResultClassification.ERROR
    assert res_err.error_code == "EVVE_UNIT_MISMATCH"

    case_align_err = VerificationCase(
        case_id="case-align-err",
        case_name="Alignment Mismatch",
        category=VerificationCategory.REFERENCE_DATA_COMPARISON,
        candidate=_make_dataset([1.0, 2.0, 3.0], indep=[0.0, 1.0, 2.0]),
        reference_dataset=_make_dataset([1.0, 2.0, 3.0], indep=[0.0, 1.5, 2.0]),
        tolerance_policy=TolerancePolicy(mode=ComparisonMode.EXACT),
    )
    res_align, _ = verify_case(case_align_err)
    assert res_align.classification == ResultClassification.ERROR
    assert res_align.error_code == "EVVE_ALIGNMENT_FAILURE"


def test_engine_explicit_unit_conversion_pass() -> None:
    case_conv = VerificationCase(
        case_id="case-conv",
        case_name="Unit Conversion",
        category=VerificationCategory.ANALYTICAL_COMPARISON,
        candidate=_make_dataset(
            [1000.0, 2000.0, 3000.0], indep=[0.0, 1000.0, 2000.0], indep_unit="ms", dep_unit="mm"
        ),
        analytical_reference=AnalyticalReferenceSpec(
            reference_id="linear",
            parameters={"a": 1.0, "b": 1.0},
            independent_unit="s",
            output_unit="m",
        ),
        comparison_policy=ComparisonPolicy(allow_unit_conversion=True),
        tolerance_policy=TolerancePolicy(mode=ComparisonMode.ABSOLUTE, atol=1e-12),
    )
    res, _ = verify_case(case_conv)
    assert res.classification == ResultClassification.PASS
