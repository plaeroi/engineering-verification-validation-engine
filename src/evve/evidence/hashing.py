"""SHA-256 canonical hashing utilities for EVVE.

Note: SHA-256 establishes content integrity identification only; it does not
alone establish cryptographic authenticity or trusted authorship.
"""

from __future__ import annotations

import hashlib
from typing import Any

from evve.contracts.datasets import VerificationDataset
from evve.contracts.references import AnalyticalReferenceSpec
from evve.evidence.canonical import canonical_dumps


def sha256_canonical(value: Any) -> str:
    """Compute lowercase SHA-256 hex digest of canonical JSON representation."""
    payload = canonical_dumps(value).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def hash_dataset(dataset: VerificationDataset) -> str:
    """Compute canonical SHA-256 digest for a VerificationDataset."""
    dep_data: object
    if isinstance(dataset.dependent[0], tuple):
        dep_data = [list(row) for row in dataset.dependent]
    else:
        dep_data = list(dataset.dependent)

    payload = {
        "dataset_id": dataset.dataset_id,
        "independent_name": dataset.independent_name,
        "dependent_name": dataset.dependent_name,
        "independent_unit": dataset.independent_unit,
        "dependent_unit": dataset.dependent_unit,
        "coordinate_frame": dataset.coordinate_frame,
        "component_labels": (
            list(dataset.component_labels) if dataset.component_labels is not None else None
        ),
        "independent": list(dataset.independent),
        "dependent": dep_data,
        "metadata": dict(dataset.metadata),
    }
    return sha256_canonical(payload)


def hash_analytical_spec(spec: AnalyticalReferenceSpec) -> str:
    """Compute canonical SHA-256 digest for an AnalyticalReferenceSpec."""
    payload = {
        "reference_id": spec.reference_id,
        "parameters": dict(spec.parameters),
        "independent_unit": spec.independent_unit,
        "output_unit": spec.output_unit,
        "output_quantity": spec.output_quantity,
        "domain_min": spec.domain_min,
        "domain_max": spec.domain_max,
        "coordinate_frame": spec.coordinate_frame,
        "assumptions": list(spec.assumptions),
        "provenance": spec.provenance,
    }
    return sha256_canonical(payload)
