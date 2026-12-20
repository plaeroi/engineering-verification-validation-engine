"""CLI and security tests for EVVE v0.2.0 convergence and grid verification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evve.cli import (
    EXIT_SUCCESS,
    EXIT_UNSUPPORTED,
    EXIT_VERIFICATION_FAIL,
    main,
)
from evve.exceptions import ContractError
from evve.io.convergence_io import parse_convergence_input, parse_refinement_study

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"


def test_cli_convergence_analyze_examples(capsys: pytest.CaptureFixture[str]) -> None:
    rc_ok = main(
        ["convergence", "analyze", str(EXAMPLES_DIR / "residuals_convergent.json"), "--json"]
    )
    assert rc_ok == EXIT_SUCCESS
    data_ok = json.loads(capsys.readouterr().out)
    assert data_ok["global_status"] == "CONVERGED"
    assert data_ok["verification_classification"] == "PASS"

    rc_div = main(["convergence", "analyze", str(EXAMPLES_DIR / "residuals_divergent.json")])
    assert rc_div == EXIT_VERIFICATION_FAIL
    assert "DIVERGING" in capsys.readouterr().out

    rc_stag = main(["convergence", "analyze", str(EXAMPLES_DIR / "residuals_stagnating.json")])
    assert rc_stag == EXIT_VERIFICATION_FAIL
    assert "STAGNATING" in capsys.readouterr().out


def test_cli_grid_analyze_and_references(capsys: pytest.CaptureFixture[str]) -> None:
    rc_ok = main(["grid", "analyze", str(EXAMPLES_DIR / "grid_second_order.json"), "--json"])
    assert rc_ok == EXIT_SUCCESS
    data = json.loads(capsys.readouterr().out)
    assert data["classification"] == "PASS"
    assert data["observed_order"]["observed_order"] == pytest.approx(2.0, abs=1e-12)
    assert data["richardson"]["extrapolated_value"] == pytest.approx(2.0, abs=1e-12)

    rc_un = main(["grid", "analyze", str(EXAMPLES_DIR / "grid_invalid_unequal_ratio.json")])
    assert rc_un == EXIT_UNSUPPORTED
    assert "UNSUPPORTED" in capsys.readouterr().out

    assert main(["grid", "references", "--json"]) == EXIT_SUCCESS
    refs = json.loads(capsys.readouterr().out)
    assert len(refs) == 3


def test_v2_schema_rejects_unknown_keys_and_bad_version() -> None:
    with pytest.raises(ContractError, match="Unsupported convergence schema_version"):
        parse_convergence_input({"schema_version": "1.0", "history": {}})

    with pytest.raises(ContractError, match="Unknown key"):
        parse_refinement_study(
            {
                "schema_version": "2.0",
                "study_id": "s1",
                "levels": [],
                "unknown_field": 123,
            }
        )
