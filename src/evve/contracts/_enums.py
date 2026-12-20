"""String enums retaining the display semantics of the original public contracts."""

from enum import StrEnum


class StringEnum(StrEnum):
    """Preserve ``str, Enum`` formatting while serializing as a JSON string."""

    def __str__(self) -> str:
        return f"{type(self).__name__}.{self.name}"

    def __format__(self, format_spec: str) -> str:
        return format(str(self), format_spec)
