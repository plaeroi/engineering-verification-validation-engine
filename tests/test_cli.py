"""CLI tests for EVVE (Gate H.36)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evve.cli import (
    EXIT_INVALID_INPUT,
    EXIT_SUCCESS,
    EXIT_UNSUPPORTED,
    EXIT_VERIFICATION_FAIL,
    main,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--version"])
    assert rc == EXIT_SUCCESS
    out = capsys.readouterr().out
    assert "evve 0.6.0" in out


def test_cli_references_list_and_inspect(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["references", "list"]) == EXIT_SUCCESS
    out = capsys.readouterr().out
    assert "linear" in out
    assert "harmonic_oscillator" in out

    assert main(["references", "inspect", "linear", "--json"]) == EXIT_SUCCESS
    inspect_data = json.loads(capsys.readouterr().out)
    assert inspect_data["reference_id"] == "linear"
    assert inspect_data["parameters"] == ["a", "b"]


def test_cli_verify_pass_and_fail_examples(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ev_dir = tmp_path / "evidence"
    rc_pass = main(
        [
            "verify",
            str(EXAMPLES_DIR / "analytical_verification.json"),
            "--evidence-dir",
            str(ev_dir),
        ]
    )
    assert rc_pass == EXIT_SUCCESS
    out_pass = capsys.readouterr().out
    assert "PASS" in out_pass
    assert "ex-linear-001" in out_pass

    # Verify saved evidence via CLI
    ev_file = ev_dir / "ex-linear-001.json"
    assert main(["evidence", "verify", str(ev_file), "--json"]) == EXIT_SUCCESS
    ev_out = json.loads(capsys.readouterr().out)
    assert ev_out["status"] == "VALID"

    # Failing example
    rc_fail = main(["verify", str(EXAMPLES_DIR / "failing_verification.json"), "--json"])
    assert rc_fail == EXIT_VERIFICATION_FAIL
    fail_json = json.loads(capsys.readouterr().out)
    assert fail_json["classification"] == "FAIL"


def test_cli_invalid_json_and_unsupported_category(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert main(["verify", str(bad_json), "--json"]) == EXIT_INVALID_INPUT
    err_out = json.loads(capsys.readouterr().out)
    assert err_out["error"]["code"] == "EVVE_UNSAFE_INPUT"

    unsup_json = tmp_path / "unsup.json"
    unsup_json.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "case_id": "unsup-1",
                "case_name": "Grid Convergence",
                "category": "grid_convergence",
                "candidate": {
                    "dataset_id": "d1",
                    "independent": [1.0, 2.0],
                    "dependent": [1.0, 2.0],
                    "independent_unit": "m",
                    "dependent_unit": "m",
                },
                "tolerance_policy": {"mode": "exact"},
            }
        ),
        encoding="utf-8",
    )
    assert main(["verify", str(unsup_json), "--json"]) == EXIT_UNSUPPORTED
    unsup_out = json.loads(capsys.readouterr().out)
    assert unsup_out["classification"] == "UNSUPPORTED"


def test_cli_schema_show_and_doctor(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["schema", "show"]) == EXIT_SUCCESS
    schema = json.loads(capsys.readouterr().out)
    assert schema["schema_version"] == "1.0"

    assert main(["doctor", "--json"]) == EXIT_SUCCESS
    doc = json.loads(capsys.readouterr().out)
    assert doc["status"] == "OK"
    assert doc["evve_version"] == "0.6.0"
