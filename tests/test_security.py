"""Security and malformed-input regression tests (Gate H.38)."""

from __future__ import annotations

from pathlib import Path

import pytest

from evve.exceptions import ContractError, ResourceLimitError, UnsafeInputError
from evve.io.json_io import parse_verification_case
from evve.io.safety import (
    MAX_JSON_DEPTH,
    safe_loads_json,
    safe_read_json_file,
    validate_safe_identifier,
    validate_safe_input_path,
)


def test_rejects_duplicate_json_keys() -> None:
    raw = '{"schema_version": "1.0", "schema_version": "2.0"}'
    with pytest.raises(UnsafeInputError, match="Duplicate JSON key"):
        safe_loads_json(raw)


def test_rejects_nonfinite_json_constants() -> None:
    with pytest.raises(UnsafeInputError, match="Non-finite JSON"):
        safe_loads_json('{"x": NaN}')
    with pytest.raises(UnsafeInputError, match="Non-finite JSON"):
        safe_loads_json('{"x": Infinity}')


def test_rejects_excessive_nesting_depth() -> None:
    nested = "[" * (MAX_JSON_DEPTH + 5) + "1" + "]" * (MAX_JSON_DEPTH + 5)
    with pytest.raises(ResourceLimitError, match="nesting depth"):
        safe_loads_json(nested)


def test_rejects_oversized_file(tmp_path: Path) -> None:
    big = tmp_path / "big.json"
    big.write_text('{"a": "' + ("x" * 1024) + '"}', encoding="utf-8")
    with pytest.raises(ResourceLimitError, match="exceeds maximum allowed"):
        safe_read_json_file(big, max_bytes=128)


def test_rejects_invalid_utf8(tmp_path: Path) -> None:
    bad_utf8 = tmp_path / "bad.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(UnsafeInputError, match="valid UTF-8"):
        safe_read_json_file(bad_utf8)


def test_rejects_path_traversal_and_unsafe_identifiers(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside.json"
    with pytest.raises(UnsafeInputError, match="escapes allowed base directory"):
        validate_safe_input_path(outside, base_dir=tmp_path)

    for bad_id in ("../secret", "a/b", "a\\b", ".hidden", ""):
        with pytest.raises(UnsafeInputError):
            validate_safe_identifier(bad_id)


def test_rejects_misspelled_schema_keys() -> None:
    payload = {
        "schema_version": "1.0",
        "case_id": "sec-01",
        "case_name": "Misspelled",
        "category": "analytical_comparison",
        "candidate": {
            "dataset_id": "d1",
            "independent": [0.0],
            "dependent": [1.0],
            "independent_unit": "1",
            "dependent_unit": "1",
        },
        "analytical_reference": {
            "reference_id": "constant",
            "parameters": {"C": 1.0},
        },
        "tolerance_policy": {
            "mode": "absolute",
            "atoll": 1e-3,  # misspelled!
        },
    }
    with pytest.raises(ContractError, match="Unknown key"):
        parse_verification_case(payload)
