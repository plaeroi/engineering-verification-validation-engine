"""Verification result and metric contracts for EVVE."""

from __future__ import annotations

from dataclasses import dataclass

from evve.contracts._enums import StringEnum
from evve.contracts.cases import ComparisonPolicy, VerificationCategory
from evve.contracts.tolerances import TolerancePolicy


class ResultClassification(StringEnum):
    """Structured verification result classification."""

    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"
    UNSUPPORTED = "UNSUPPORTED"
    ERROR = "ERROR"


@dataclass(frozen=True, slots=True)
class ErrorMetrics:
    """Deterministic discrete numerical error metrics.

    All discrete norms are explicitly unweighted discrete vector norms over the
    evaluated sample components, not continuous physical-domain integrals.
    """

    sample_count: int
    component_count: int
    max_abs_error: float
    mean_abs_error: float
    rmse: float
    l1_norm: float
    l2_norm: float
    linf_norm: float
    relative_l2_error: float | None
    max_relative_error: float | None
    undefined_relative_count: int
    norm_definition: str = "unweighted_discrete"

    def to_dict(self) -> dict[str, object]:
        """Serialize metrics to a deterministic dictionary."""
        return {
            "sample_count": self.sample_count,
            "component_count": self.component_count,
            "max_abs_error": self.max_abs_error,
            "mean_abs_error": self.mean_abs_error,
            "rmse": self.rmse,
            "l1_norm": self.l1_norm,
            "l2_norm": self.l2_norm,
            "linf_norm": self.linf_norm,
            "relative_l2_error": self.relative_l2_error,
            "max_relative_error": self.max_relative_error,
            "undefined_relative_count": self.undefined_relative_count,
            "norm_definition": self.norm_definition,
        }


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Structured result returned by the EVVE verification engine."""

    case_id: str
    case_name: str
    category: VerificationCategory
    classification: ResultClassification
    reference_id: str
    sample_count: int
    metrics: ErrorMetrics | None
    tolerance_policy: TolerancePolicy
    comparison_policy: ComparisonPolicy
    passed_point_count: int | None = None
    failed_point_count: int | None = None
    max_normalized_residual: float | None = None
    warnings: tuple[str, ...] = ()
    error_code: str | None = None
    error_message: str | None = None
    evidence_id: str | None = None
    evidence_digest: str | None = None
