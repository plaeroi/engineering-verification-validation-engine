"""Model-to-experiment validation comparison and CLI tests (Gate G.43-G.50)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from evve import (
    ExperimentalObservation,
    ResultClassification,
    SamplingMethod,
    SimulationPrediction,
    ValidationCase,
    ValidationCondition,
    ValidationPolicy,
    validate_experimental_case,
)
from evve.cli import EXIT_SUCCESS, main
from evve.exceptions import ContractError
from evve.io.validation_io import parse_validation_case


def test_gate_g43_g44_discrepancy_and_correlated_discrepancy() -> None:
    obs = ExperimentalObservation(
        observation_id="obs-1",
        quantity_name="velocity",
        value=10.0,
        unit="m/s",
        standard_uncertainty=0.4,
    )
    pred = SimulationPrediction(
        prediction_id="pred-1",
        quantity_name="velocity",
        value=10.5,
        unit="m/s",
        numerical_uncertainty=0.3,
    )

    # Independent: d = +0.5, u_d = 0.5, z = 1.0
    case_indep = ValidationCase(
        case_id="val-indep",
        case_name="Independent Discrepancy",
        observations=(obs,),
        predictions=(pred,),
        policy=ValidationPolicy(coverage_factor=2.0, require_uncertainty=True),
    )
    res = validate_experimental_case(case_indep)
    assert res.classification == ResultClassification.PASS
    assert res.pointwise[0].discrepancy == pytest.approx(0.5)
    assert res.pointwise[0].combined_uncertainty == pytest.approx(0.5)
    assert res.pointwise[0].standardized_discrepancy == pytest.approx(1.0)

    # Correlated: cov = 0.06 -> u_d^2 = 0.09 + 0.16 - 0.12 = 0.13
    case_corr = ValidationCase(
        case_id="val-corr",
        case_name="Correlated Discrepancy",
        observations=(obs,),
        predictions=(pred,),
        policy=ValidationPolicy(
            coverage_factor=1.0,
            require_uncertainty=True,
            prediction_observation_cov=0.06,
        ),
    )
    res_corr = validate_experimental_case(case_corr)
    assert res_corr.pointwise[0].combined_uncertainty == pytest.approx(math.sqrt(0.13), rel=1e-12)
    # |d| = 0.5 > 1.0 * sqrt(0.13) -> FAIL
    assert res_corr.classification == ResultClassification.FAIL


def test_gate_g46_to_g49_missing_uncertainty_condition_and_unit_mismatch() -> None:
    obs = ExperimentalObservation(
        observation_id="o1",
        quantity_name="pressure",
        value=100.0,
        unit="Pa",
        conditions=ValidationCondition(independent_vars={"Re": (1e5, "1")}),
    )
    pred_no_unc = SimulationPrediction(
        prediction_id="p1",
        quantity_name="pressure",
        value=100.0,
        unit="Pa",
        conditions=ValidationCondition(independent_vars={"Re": (1e5, "1")}),
    )
    # Missing required uncertainty -> INCONCLUSIVE
    r_no_unc = validate_experimental_case(
        ValidationCase(
            case_id="v-nounc",
            case_name="Missing Unc",
            observations=(obs,),
            predictions=(pred_no_unc,),
            policy=ValidationPolicy(coverage_factor=2.0, require_uncertainty=True),
        )
    )
    assert r_no_unc.classification == ResultClassification.INCONCLUSIVE

    # Condition mismatch -> INCONCLUSIVE
    pred_cond = SimulationPrediction(
        prediction_id="p2",
        quantity_name="pressure",
        value=100.0,
        unit="Pa",
        conditions=ValidationCondition(independent_vars={"Re": (2e5, "1")}),
    )
    r_cond = validate_experimental_case(
        ValidationCase(
            case_id="v-cond",
            case_name="Cond Mismatch",
            observations=(obs,),
            predictions=(pred_cond,),
            policy=ValidationPolicy(abs_discrepancy_tol=1.0, condition_atol=100.0),
        )
    )
    assert r_cond.classification == ResultClassification.INCONCLUSIVE

    # Sampling method mismatch -> INCONCLUSIVE
    pred_avg = SimulationPrediction(
        prediction_id="p3",
        quantity_name="pressure",
        value=100.0,
        unit="Pa",
        sampling_method=SamplingMethod.SPATIAL_AVERAGE,
        conditions=ValidationCondition(independent_vars={"Re": (1e5, "1")}),
    )
    r_samp = validate_experimental_case(
        ValidationCase(
            case_id="v-samp",
            case_name="Sampling Mismatch",
            observations=(obs,),
            predictions=(pred_avg,),
            policy=ValidationPolicy(abs_discrepancy_tol=1.0),
        )
    )
    assert r_samp.classification == ResultClassification.INCONCLUSIVE

    # Unit mismatch -> ERROR
    pred_bad_unit = SimulationPrediction(
        prediction_id="p4",
        quantity_name="pressure",
        value=100.0,
        unit="m",
        conditions=ValidationCondition(independent_vars={"Re": (1e5, "1")}),
    )
    r_unit = validate_experimental_case(
        ValidationCase(
            case_id="v-unit",
            case_name="Unit Mismatch",
            observations=(obs,),
            predictions=(pred_bad_unit,),
            policy=ValidationPolicy(abs_discrepancy_tol=1.0),
        )
    )
    assert r_unit.classification == ResultClassification.ERROR
    assert r_unit.error_code == "EVVE_UNIT_MISMATCH"


def test_validation_cli_and_schema_security(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ContractError, match="Unknown key"):
        parse_validation_case({"schema_version": "4.0", "bad_key": 1})

    ta_file = tmp_path / "ta.json"
    ta_file.write_text(
        json.dumps({"schema_version": "4.0", "observations": [8.0, 10.0, 12.0], "unit": "m"}),
        encoding="utf-8",
    )
    assert main(["uncertainty", "type-a", str(ta_file), "--json"]) == EXIT_SUCCESS
    ta_out = json.loads(capsys.readouterr().out)
    assert ta_out["mean"] == pytest.approx(10.0)

    val_file = tmp_path / "val.json"
    val_file.write_text(
        json.dumps(
            {
                "schema_version": "4.0",
                "case_id": "cli-val-1",
                "case_name": "CLI Validation",
                "observations": [
                    {
                        "observation_id": "o1",
                        "quantity_name": "velocity",
                        "value": 10.0,
                        "unit": "m/s",
                        "standard_uncertainty": 0.4,
                    }
                ],
                "predictions": [
                    {
                        "prediction_id": "p1",
                        "quantity_name": "velocity",
                        "value": 10.5,
                        "unit": "m/s",
                        "numerical_uncertainty": 0.3,
                    }
                ],
                "policy": {"coverage_factor": 2.0, "require_uncertainty": True},
            }
        ),
        encoding="utf-8",
    )
    assert main(["validation", "compare", str(val_file), "--json"]) == EXIT_SUCCESS
    v_out = json.loads(capsys.readouterr().out)
    assert v_out["classification"] == "PASS"
    assert v_out["evidence_digest"] is not None
