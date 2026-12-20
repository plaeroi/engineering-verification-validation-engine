"""Deterministic canonical JSON serialization for EVVE."""

from __future__ import annotations

import json
import math
import unicodedata
from typing import Any

from evve.exceptions import EvidenceIntegrityError


def normalize_for_canonical(value: Any) -> Any:
    """Recursively normalize Python values for deterministic canonical JSON.

    - Rejects NaN, Inf, -Inf, and unsupported non-JSON types.
    - Normalizes negative zero (-0.0) to 0.0.
    - Normalizes Unicode strings to NFC.
    - Sorts dictionary keys deterministically.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise EvidenceIntegrityError(
                f"Non-finite float {value!r} cannot be canonically serialized."
            )
        return 0.0 if value == 0.0 else value
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, (list, tuple)):
        return [normalize_for_canonical(item) for item in value]
    if isinstance(value, dict):
        normalized: dict[str, Any] = {}
        for k in sorted(value.keys(), key=str):
            if not isinstance(k, str):
                raise EvidenceIntegrityError(
                    f"Canonical JSON requires string keys, got {type(k).__name__}."
                )
            normalized[unicodedata.normalize("NFC", k)] = normalize_for_canonical(value[k])
        return normalized
    raise EvidenceIntegrityError(
        f"Unsupported type for canonical serialization: {type(value).__name__}."
    )


def canonical_dumps(value: Any) -> str:
    """Serialize a value to deterministic, compact UTF-8 canonical JSON."""
    normalized = normalize_for_canonical(value)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
