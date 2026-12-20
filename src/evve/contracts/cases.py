"""Verification case contract for EVVE."""

from __future__ import annotations

from dataclasses import dataclass, field

from evve.contracts._enums import StringEnum
from evve.contracts._validators import validate_non_empty_str
from evve.contracts.datasets import VerificationDataset
from evve.contracts.references import AnalyticalReferenceSpec
from evve.contracts.tolerances import ComparisonMode, TolerancePolicy
from evve.exceptions import ContractError


class VerificationCategory(StringEnum):
    """Explicit verification and validation categories.

    Phase 1 implements:
        - ANALYTICAL_COMPARISON
        - REFERENCE_DATA_COMPARISON
        - REGRESSION_CHECK

    Reserved for future phases (classified as UNSUPPORTED in Phase 1):
        - GRID_CONVERGENCE
        - CONSERVATION
        - EXPERIMENTAL_VALIDATION
        - UNCERTAINTY_QUANTIFICATION
    """

    ANALYTICAL_COMPARISON = "analytical_comparison"
    REFERENCE_DATA_COMPARISON = "reference_data_comparison"
    REGRESSION_CHECK = "regression_check"

    # Reserved future categories
    GRID_CONVERGENCE = "grid_convergence"
    CONSERVATION = "conservation"
    EXPERIMENTAL_VALIDATION = "experimental_validation"
    UNCERTAINTY_QUANTIFICATION = "uncertainty_quantification"


IMPLEMENTED_CATEGORIES: frozenset[VerificationCategory] = frozenset(
    {
        VerificationCategory.ANALYTICAL_COMPARISON,
        VerificationCategory.REFERENCE_DATA_COMPARISON,
        VerificationCategory.REGRESSION_CHECK,
    }
)


@dataclass(frozen=True, slots=True)
class ComparisonPolicy:
    """Policy governing unit compatibility, frame checks, and alignment behavior."""

    allow_unit_conversion: bool = False
    require_same_frame: bool = True
    allow_duplicate_coordinates: bool = False
    require_sorted_coordinates: bool = False


@dataclass(frozen=True, slots=True)
class VerificationCase:
    """Complete verification case definition."""

    case_id: str
    case_name: str
    category: VerificationCategory
    candidate: VerificationDataset
    analytical_reference: AnalyticalReferenceSpec | None = None
    reference_dataset: VerificationDataset | None = None
    comparison_policy: ComparisonPolicy = field(default_factory=ComparisonPolicy)
    tolerance_policy: TolerancePolicy = field(
        default_factory=lambda: TolerancePolicy(mode=ComparisonMode.EXACT)
    )
    required_evidence: tuple[str, ...] = (
        "candidate_digest",
        "reference_spec",
        "metrics",
        "classification",
    )
    description: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "case_id", validate_non_empty_str(self.case_id, "case_id"))
        object.__setattr__(self, "case_name", validate_non_empty_str(self.case_name, "case_name"))

        if not isinstance(self.category, VerificationCategory):
            try:
                object.__setattr__(self, "category", VerificationCategory(self.category))
            except ValueError as exc:
                raise ContractError(
                    f"Unknown verification category: {self.category!r}.",
                    details={"category": repr(self.category)},
                ) from exc

        if self.description is not None:
            object.__setattr__(
                self, "description", validate_non_empty_str(self.description, "description")
            )

        if self.category in IMPLEMENTED_CATEGORIES:
            if self.category == VerificationCategory.ANALYTICAL_COMPARISON:
                if self.analytical_reference is None:
                    raise ContractError(
                        "ANALYTICAL_COMPARISON requires analytical_reference to be provided."
                    )
                if self.reference_dataset is not None:
                    raise ContractError(
                        "ANALYTICAL_COMPARISON must not specify both analytical_reference "
                        "and reference_dataset."
                    )
            else:
                if self.reference_dataset is None:
                    raise ContractError(
                        f"{self.category.value} requires reference_dataset to be provided."
                    )
                if self.analytical_reference is not None:
                    raise ContractError(
                        f"{self.category.value} must not specify analytical_reference."
                    )
