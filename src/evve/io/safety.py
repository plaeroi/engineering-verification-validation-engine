"""Security, resource-limit, and atomic filesystem safety utilities for EVVE."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from evve.exceptions import ResourceLimitError, UnsafeInputError

MAX_JSON_BYTES: int = 10 * 1024 * 1024  # 10 MiB
MAX_JSON_DEPTH: int = 64
SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_safe_identifier(identifier: str, label: str = "identifier") -> str:
    """Validate that an identifier is safe for use as a filename stem."""
    if not isinstance(identifier, str) or not SAFE_ID_PATTERN.match(identifier):
        raise UnsafeInputError(
            f"Unsafe {label}: {identifier!r}. Must match {SAFE_ID_PATTERN.pattern}.",
            details={"label": label, "value": repr(identifier)},
        )
    if ".." in identifier:
        raise UnsafeInputError(f"Unsafe {label} containing '..': {identifier!r}.")
    return identifier


def validate_safe_input_path(path: Path, *, base_dir: Path | None = None) -> Path:
    """Validate a file path against null bytes, symlinks, and directory traversal."""
    path_str = str(path)
    if "\x00" in path_str:
        raise UnsafeInputError("Path contains null byte.")

    if path.is_symlink():
        raise UnsafeInputError(
            f"Refusing to read/write symlink path: {path}.",
            details={"path": path_str},
        )

    resolved = path.resolve()
    if base_dir is not None:
        base_resolved = base_dir.resolve()
        try:
            resolved.relative_to(base_resolved)
        except ValueError as exc:
            raise UnsafeInputError(
                f"Path {path} escapes allowed base directory {base_dir}.",
                details={"path": path_str, "base_dir": str(base_dir)},
            ) from exc
    return resolved


def _reject_nonfinite_constant(constant: str) -> Any:
    raise UnsafeInputError(
        f"Non-finite JSON numeric constant {constant!r} is forbidden.",
        details={"constant": constant},
    )


def _reject_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise UnsafeInputError(
                f"Duplicate JSON key detected: {key!r}.",
                details={"key": key},
            )
        obj[key] = val
    return obj


def _check_json_depth(value: Any, max_depth: int = MAX_JSON_DEPTH, depth: int = 0) -> None:
    if depth > max_depth:
        raise ResourceLimitError(
            f"JSON nesting depth exceeds maximum limit of {max_depth}.",
            details={"max_depth": max_depth},
        )
    if isinstance(value, dict):
        for v in value.values():
            _check_json_depth(v, max_depth, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _check_json_depth(item, max_depth, depth + 1)


def safe_loads_json(raw_text: str, *, max_bytes: int = MAX_JSON_BYTES) -> Any:
    """Parse JSON text strictly: bounded size, bounded depth, no duplicate keys, no NaN/Inf."""
    encoded_len = len(raw_text.encode("utf-8", errors="strict"))
    if encoded_len > max_bytes:
        raise ResourceLimitError(
            f"JSON payload size ({encoded_len} bytes) exceeds limit ({max_bytes} bytes).",
            details={"size_bytes": encoded_len, "max_bytes": max_bytes},
        )
    try:
        parsed = json.loads(
            raw_text,
            parse_constant=_reject_nonfinite_constant,
            object_pairs_hook=_reject_duplicate_keys_hook,
        )
    except UnsafeInputError:
        raise
    except RecursionError as exc:
        raise ResourceLimitError("JSON nesting depth exceeded parser recursion limit.") from exc
    except json.JSONDecodeError as exc:
        raise UnsafeInputError(
            f"Malformed JSON input: {exc.msg} (line {exc.lineno}, column {exc.colno}).",
            details={"line": exc.lineno, "column": exc.colno},
        ) from exc

    _check_json_depth(parsed, MAX_JSON_DEPTH)
    return parsed


def safe_read_json_file(
    path: Path,
    *,
    base_dir: Path | None = None,
    max_bytes: int = MAX_JSON_BYTES,
) -> Any:
    """Safely read and parse a JSON file with size, symlink, and UTF-8 checks."""
    resolved = validate_safe_input_path(path, base_dir=base_dir)
    if not resolved.exists():
        raise UnsafeInputError(f"Input file does not exist: {path}.")
    if not resolved.is_file():
        raise UnsafeInputError(f"Input path is not a regular file: {path}.")

    size = resolved.stat().st_size
    if size > max_bytes:
        raise ResourceLimitError(
            f"File size ({size} bytes) exceeds maximum allowed ({max_bytes} bytes).",
            details={"path": str(path), "size_bytes": size, "max_bytes": max_bytes},
        )

    try:
        raw_bytes = resolved.read_bytes()
        raw_text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise UnsafeInputError(
            f"File {path} is not valid UTF-8: {exc}.",
            details={"path": str(path)},
        ) from exc

    return safe_loads_json(raw_text, max_bytes=max_bytes)


def atomic_write_text(
    path: Path,
    content: str,
    *,
    overwrite: bool = True,
    base_dir: Path | None = None,
) -> Path:
    """Atomically write UTF-8 text to ``path`` via temporary file and os.replace."""
    resolved = validate_safe_input_path(path, base_dir=base_dir)
    if resolved.exists() and not overwrite:
        raise UnsafeInputError(
            f"Target file already exists and overwrite is False: {path}.",
            details={"path": str(path)},
        )
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=resolved.parent,
            prefix=f".{resolved.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, resolved)
        return resolved
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
