"""Analytical reference library and registry for EVVE."""

from evve.references.analytical import BUILTIN_REFERENCES, RegisteredReference
from evve.references.registry import DEFAULT_REGISTRY, ReferenceRegistry

__all__ = [
    "BUILTIN_REFERENCES",
    "DEFAULT_REGISTRY",
    "ReferenceRegistry",
    "RegisteredReference",
]
