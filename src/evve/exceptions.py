"""Typed exception hierarchy and stable machine-readable error codes for EVVE."""

from __future__ import annotations

from typing import Any


class EVVEError(Exception):
    """Base exception for all EVVE domain, numerical, and security errors."""

    default_code: str = "EVVE_ERROR"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.default_code
        self.details: dict[str, Any] = dict(details) if details is not None else {}

    def to_dict(self) -> dict[str, Any]:
        """Return a machine-readable representation of the error."""
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            payload["details"] = self.details
        return payload


class ContractError(EVVEError):
    """Raised when a scientific data contract is structurally or semantically invalid."""

    default_code = "EVVE_INVALID_CONTRACT"


class ToleranceError(ContractError):
    """Raised when a tolerance specification is invalid (e.g. negative, NaN, infinite)."""

    default_code = "EVVE_INVALID_TOLERANCE"


class UnitError(ContractError):
    """Base error for unit-related failures."""

    default_code = "EVVE_UNIT_ERROR"


class UnsupportedUnitError(UnitError):
    """Raised when a unit string is unknown or not supported in Phase 1."""

    default_code = "EVVE_UNSUPPORTED_UNIT"


class UnitMismatchError(UnitError):
    """Raised when two units are incompatible or cannot be safely converted."""

    default_code = "EVVE_UNIT_MISMATCH"


class AlignmentError(EVVEError):
    """Raised when candidate and reference datasets fail pointwise alignment."""

    default_code = "EVVE_ALIGNMENT_FAILURE"


class NumericalRangeError(EVVEError):
    """Raised when finite inputs produce metrics outside the finite float range."""

    default_code = "EVVE_NUMERICAL_RANGE_ERROR"


class ReferenceError(EVVEError):
    """Base error for analytical or reference dataset failures."""

    default_code = "EVVE_REFERENCE_ERROR"


class UnknownReferenceError(ReferenceError):
    """Raised when a requested reference identifier is not registered."""

    default_code = "EVVE_UNKNOWN_REFERENCE"


class UnsupportedDomainError(ReferenceError):
    """Raised when evaluation coordinates or parameters violate reference domain assumptions."""

    default_code = "EVVE_UNSUPPORTED_DOMAIN"


class EvidenceIntegrityError(EVVEError):
    """Raised when evidence digests, schemas, or provenance checks fail."""

    default_code = "EVVE_EVIDENCE_INTEGRITY_FAILURE"


class UnsafeInputError(EVVEError):
    """Raised when input fails security validation (path traversal, duplicate keys, etc.)."""

    default_code = "EVVE_UNSAFE_INPUT"


class ResourceLimitError(EVVEError):
    """Raised when an input exceeds configured size, depth, or sample-count limits."""

    default_code = "EVVE_RESOURCE_LIMIT_EXCEEDED"


class UnsupportedVerificationError(EVVEError):
    """Raised when a requested verification category or mode is not implemented in Phase 1."""

    default_code = "EVVE_UNSUPPORTED_VERIFICATION"
