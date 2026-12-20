"""Shared primitive validators for EVVE scientific contracts."""

from __future__ import annotations

import math
from typing import Any

from evve.exceptions import ContractError, ResourceLimitError

MAX_STRING_LENGTH: int = 4096
MAX_DATASET_SAMPLES: int = 100_000
MAX_COMPONENTS: int = 64


def validate_non_empty_str(value: Any, field_name: str, *, max_len: int = MAX_STRING_LENGTH) -> str:
    """Validate that a value is a non-empty, bounded string."""
    if not isinstance(value, str):
        raise ContractError(
            f"{field_name} must be a string, got {type(value).__name__}.",
            details={"field": field_name},
        )
    stripped = value.strip()
    if not stripped:
        raise ContractError(
            f"{field_name} must be a non-empty string.",
            details={"field": field_name},
        )
    if len(value) > max_len:
        raise ResourceLimitError(
            f"{field_name} exceeds maximum length of {max_len} characters.",
            details={"field": field_name, "length": len(value), "max_length": max_len},
        )
    return value


def validate_finite_float(value: Any, field_name: str) -> float:
    """Validate that a value is a finite real number (rejecting bool, NaN, Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(
            f"{field_name} must be a finite real number, got {type(value).__name__}.",
            details={"field": field_name},
        )
    result = float(value)
    if not math.isfinite(result):
        raise ContractError(
            f"{field_name} must be finite, got {value!r}.",
            details={"field": field_name},
        )
    return result
