"""Deterministic registry for analytical reference functions."""

from __future__ import annotations

from evve.contracts.datasets import VerificationDataset
from evve.contracts.references import AnalyticalReferenceMetadata, AnalyticalReferenceSpec
from evve.exceptions import UnknownReferenceError
from evve.references.analytical import BUILTIN_REFERENCES, RegisteredReference


class ReferenceRegistry:
    """Deterministic lookup and evaluation registry for analytical references."""

    def __init__(self, entries: tuple[RegisteredReference, ...] = BUILTIN_REFERENCES) -> None:
        self._entries: dict[str, RegisteredReference] = {
            entry.metadata.reference_id: entry
            for entry in sorted(entries, key=lambda e: e.metadata.reference_id)
        }

    def list_ids(self) -> tuple[str, ...]:
        """Return sorted list of registered reference identifiers."""
        return tuple(self._entries.keys())

    def list_metadata(self) -> tuple[AnalyticalReferenceMetadata, ...]:
        """Return metadata for all registered references in deterministic order."""
        return tuple(entry.metadata for entry in self._entries.values())

    def get(self, reference_id: str) -> RegisteredReference:
        """Return a registered reference or raise UnknownReferenceError."""
        entry = self._entries.get(reference_id)
        if entry is None:
            raise UnknownReferenceError(
                f"Unknown analytical reference: {reference_id!r}.",
                details={"reference_id": reference_id, "available": list(self._entries.keys())},
            )
        return entry

    def inspect(self, reference_id: str) -> AnalyticalReferenceMetadata:
        """Return metadata for a registered reference."""
        return self.get(reference_id).metadata

    def evaluate_spec(
        self,
        spec: AnalyticalReferenceSpec,
        coordinates: tuple[float, ...],
    ) -> VerificationDataset:
        """Validate parameters/domain and evaluate an analytical reference into a dataset."""
        entry = self.get(spec.reference_id)
        entry.validate_parameters(spec.parameters)
        entry.validate_domain(coordinates, spec.domain_min, spec.domain_max)
        values = entry.evaluate(coordinates, spec.parameters)
        return VerificationDataset(
            dataset_id=f"ref:{spec.reference_id}",
            independent=coordinates,
            dependent=values,
            independent_unit=spec.independent_unit,
            dependent_unit=spec.output_unit,
            independent_name="x",
            dependent_name=spec.output_quantity,
            coordinate_frame=spec.coordinate_frame,
            allow_duplicates=True,
        )


DEFAULT_REGISTRY = ReferenceRegistry()
