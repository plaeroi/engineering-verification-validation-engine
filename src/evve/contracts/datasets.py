"""Typed verification dataset contract for EVVE."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from evve.contracts._validators import (
    MAX_COMPONENTS,
    MAX_DATASET_SAMPLES,
    validate_finite_float,
    validate_non_empty_str,
)
from evve.exceptions import ContractError, ResourceLimitError


@dataclass(frozen=True, slots=True)
class VerificationDataset:
    """Typed verification dataset with explicit coordinates, units, and ordering semantics.

    Attributes:
        dataset_id: Unique dataset identifier.
        independent: Independent variable coordinates (1D sequence of finite floats).
        dependent: Dependent variable values (1D scalar sequence or 2D N x K component matrix).
        independent_unit: Unit string for independent variable.
        dependent_unit: Unit string for dependent variable.
        independent_name: Name of independent variable.
        dependent_name: Name of dependent variable.
        coordinate_frame: Optional coordinate frame identifier.
        component_labels: Optional labels for each dependent component.
        metadata: Optional immutable-copied metadata dictionary.
        source_digest: Optional SHA-256 hex digest of original source artifact.
        allow_duplicates: Whether duplicate independent coordinates are permitted.
        require_sorted: Whether strictly/weakly increasing independent coordinates are required.
    """

    dataset_id: str
    independent: tuple[float, ...]
    dependent: tuple[float, ...] | tuple[tuple[float, ...], ...]
    independent_unit: str
    dependent_unit: str
    independent_name: str = "x"
    dependent_name: str = "y"
    coordinate_frame: str | None = None
    component_labels: tuple[str, ...] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    source_digest: str | None = None
    allow_duplicates: bool = False
    require_sorted: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "dataset_id", validate_non_empty_str(self.dataset_id, "dataset_id")
        )
        object.__setattr__(
            self,
            "independent_unit",
            validate_non_empty_str(self.independent_unit, "independent_unit"),
        )
        object.__setattr__(
            self,
            "dependent_unit",
            validate_non_empty_str(self.dependent_unit, "dependent_unit"),
        )
        object.__setattr__(
            self,
            "independent_name",
            validate_non_empty_str(self.independent_name, "independent_name"),
        )
        object.__setattr__(
            self,
            "dependent_name",
            validate_non_empty_str(self.dependent_name, "dependent_name"),
        )

        if self.coordinate_frame is not None:
            object.__setattr__(
                self,
                "coordinate_frame",
                validate_non_empty_str(self.coordinate_frame, "coordinate_frame"),
            )
        if self.source_digest is not None:
            object.__setattr__(
                self,
                "source_digest",
                validate_non_empty_str(self.source_digest, "source_digest"),
            )

        if not isinstance(self.independent, Sequence) or isinstance(self.independent, (str, bytes)):
            raise ContractError("independent must be a sequence of finite numbers.")
        n_indep = len(self.independent)
        if n_indep == 0:
            raise ContractError("Dataset independent coordinates must be non-empty.")
        if n_indep > MAX_DATASET_SAMPLES:
            raise ResourceLimitError(
                f"Dataset sample count {n_indep} exceeds maximum {MAX_DATASET_SAMPLES}.",
                details={"sample_count": n_indep, "limit": MAX_DATASET_SAMPLES},
            )
        indep_tuple = tuple(
            validate_finite_float(val, f"independent[{idx}]")
            for idx, val in enumerate(self.independent)
        )
        object.__setattr__(self, "independent", indep_tuple)

        if not isinstance(self.dependent, Sequence) or isinstance(self.dependent, (str, bytes)):
            raise ContractError("dependent must be a sequence of finite numbers or vectors.")
        n_dep = len(self.dependent)
        if n_dep == 0:
            raise ContractError("Dataset dependent values must be non-empty.")
        if n_dep != n_indep:
            raise ContractError(
                f"Dataset length mismatch: independent has {n_indep} samples, "
                f"dependent has {n_dep} samples.",
                details={"independent_count": n_indep, "dependent_count": n_dep},
            )

        first = self.dependent[0]
        if isinstance(first, Sequence) and not isinstance(first, (str, bytes)):
            n_comp = len(first)
            if n_comp == 0:
                raise ContractError("Dependent component vectors must be non-empty.")
            if n_comp > MAX_COMPONENTS:
                raise ResourceLimitError(
                    f"Component count {n_comp} exceeds maximum {MAX_COMPONENTS}.",
                    details={"component_count": n_comp, "limit": MAX_COMPONENTS},
                )
            rows: list[tuple[float, ...]] = []
            for row_idx, row in enumerate(self.dependent):
                if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
                    raise ContractError(
                        f"dependent[{row_idx}] must be a sequence of length {n_comp}."
                    )
                if len(row) != n_comp:
                    raise ContractError(
                        f"Inconsistent component count at dependent[{row_idx}]: "
                        f"expected {n_comp}, got {len(row)}."
                    )
                rows.append(
                    tuple(
                        validate_finite_float(val, f"dependent[{row_idx}][{c_idx}]")
                        for c_idx, val in enumerate(row)
                    )
                )
            object.__setattr__(self, "dependent", tuple(rows))
            component_count = n_comp
        else:
            dep_tuple = tuple(
                validate_finite_float(val, f"dependent[{idx}]")
                for idx, val in enumerate(self.dependent)
            )
            object.__setattr__(self, "dependent", dep_tuple)
            component_count = 1

        if self.component_labels is not None:
            if not isinstance(self.component_labels, Sequence) or isinstance(
                self.component_labels, (str, bytes)
            ):
                raise ContractError("component_labels must be a sequence of strings.")
            labels = tuple(
                validate_non_empty_str(lbl, f"component_labels[{idx}]")
                for idx, lbl in enumerate(self.component_labels)
            )
            if len(labels) != component_count:
                raise ContractError(
                    f"component_labels length ({len(labels)}) must match "
                    f"component count ({component_count})."
                )
            object.__setattr__(self, "component_labels", labels)

        if not self.allow_duplicates and len(set(indep_tuple)) != len(indep_tuple):
            raise ContractError(
                f"Dataset '{self.dataset_id}' contains duplicate independent coordinates "
                "and allow_duplicates is False."
            )

        if self.require_sorted and any(
            indep_tuple[i] > indep_tuple[i + 1] for i in range(len(indep_tuple) - 1)
        ):
            raise ContractError(
                f"Dataset '{self.dataset_id}' is not sorted in non-decreasing order "
                "and require_sorted is True."
            )

        if not isinstance(self.metadata, Mapping):
            raise ContractError("metadata must be a mapping.")
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def sample_count(self) -> int:
        """Return number of samples."""
        return len(self.independent)

    @property
    def component_count(self) -> int:
        """Return number of dependent components per sample."""
        if isinstance(self.dependent[0], tuple):
            return len(self.dependent[0])
        return 1

    @property
    def is_sorted(self) -> bool:
        """Return True if independent coordinates are non-decreasing."""
        return all(
            self.independent[i] <= self.independent[i + 1] for i in range(len(self.independent) - 1)
        )

    def flat_dependent(self) -> tuple[float, ...]:
        """Return dependent values as a flat tuple in row-major order."""
        if isinstance(self.dependent[0], tuple):
            return tuple(val for row in self.dependent for val in row)
        return self.dependent
