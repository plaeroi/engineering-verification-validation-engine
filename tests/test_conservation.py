"""Conservation auditing, flux/source/storage integration, and metamorphic tests (Sections 9-12)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evve import (
    BalanceNormalization,
    BoundaryFlux,
    ConservationCase,
    ConservationPolicy,
    ConservedQuantity,
    ConservedQuantityKind,
    ControlVolume,
    FluxMode,
    ResultClassification,
    SourceMode,
    SourceTerm,
    StorageMode,
    StorageTerm,
    audit_conservation,
    integrate_boundary_flux,
    integrate_source_term,
)
from evve.cli import EXIT_SUCCESS, main
from evve.exceptions import ContractError, UnsupportedVerificationError
from evve.io.conservation_io import parse_conservation_case


def _mass_cv(
    *, steady: bool = True, boundaries: tuple[str, ...] = ("inlet", "outlet")
) -> ControlVolume:
    return ControlVolume(
        cv_id="cv-1",
        conserved_quantity=ConservedQuantity(
            name="mass", kind=ConservedQuantityKind.MASS, rate_unit="kg/s", quantity_unit="kg"
        ),
        steady_state=steady,
        boundary_ids=boundaries,
    )


def test_section_9_1_to_9_5_balances() -> None:
    # 9.1 Steady mass balance: -2 + 2 = 0
    c_pass = ConservationCase(
        case_id="mass-pass",
        case_name="Steady Mass Balance",
        control_volume=_mass_cv(steady=True),
        boundary_fluxes=(
            BoundaryFlux(
                boundary_id="inlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=-2.0
            ),
            BoundaryFlux(
                boundary_id="outlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=2.0
            ),
        ),
        policy=ConservationPolicy(atol=0.0, rtol=0.0),
    )
    r_pass = audit_conservation(c_pass)
    assert r_pass.classification == ResultClassification.PASS
    assert r_pass.diagnostic is not None
    assert r_pass.diagnostic.conservation_residual == 0.0

    # 9.2 Mass imbalance: -2 + 2.1 = +0.1 -> FAIL under atol=0.01
    c_fail = ConservationCase(
        case_id="mass-fail",
        case_name="Mass Imbalance",
        control_volume=_mass_cv(steady=True),
        boundary_fluxes=(
            BoundaryFlux(
                boundary_id="inlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=-2.0
            ),
            BoundaryFlux(
                boundary_id="outlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=2.1
            ),
        ),
        policy=ConservationPolicy(atol=0.01, rtol=0.0),
    )
    r_fail = audit_conservation(c_fail)
    assert r_fail.classification == ResultClassification.FAIL
    assert r_fail.diagnostic is not None
    assert r_fail.diagnostic.conservation_residual == pytest.approx(0.1)

    # 9.3 Mass generation: -2 + 3 - 1 = 0
    c_gen = ConservationCase(
        case_id="mass-gen",
        case_name="Mass Generation",
        control_volume=_mass_cv(steady=True),
        boundary_fluxes=(
            BoundaryFlux(
                boundary_id="inlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=-2.0
            ),
            BoundaryFlux(
                boundary_id="outlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=3.0
            ),
        ),
        source_terms=(
            SourceTerm(
                source_id="src-1",
                mode=SourceMode.INTEGRATED,
                unit="kg/s",
                description="Generation",
                integrated_rate=1.0,
            ),
        ),
    )
    assert audit_conservation(c_gen).classification == ResultClassification.PASS

    # 9.4 Transient accumulation: storage(+2) + (-5 + 3) - 0 = 0
    c_trans = ConservationCase(
        case_id="mass-trans",
        case_name="Transient Accumulation",
        control_volume=_mass_cv(steady=False),
        boundary_fluxes=(
            BoundaryFlux(
                boundary_id="inlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=-5.0
            ),
            BoundaryFlux(
                boundary_id="outlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=3.0
            ),
        ),
        storage=StorageTerm(
            mode=StorageMode.EXPLICIT_RATE,
            unit="kg/s",
            definition="dM/dt",
            storage_rate=2.0,
        ),
    )
    assert audit_conservation(c_trans).classification == ResultClassification.PASS

    # 9.5 Energy balance: +100 W outward, +100 W source, 0 storage -> R = 0 W
    cv_e = ControlVolume(
        cv_id="cv-e",
        conserved_quantity=ConservedQuantity(
            name="total_energy", kind=ConservedQuantityKind.ENERGY, rate_unit="W", quantity_unit="J"
        ),
        steady_state=True,
        boundary_ids=("wall",),
    )
    c_e = ConservationCase(
        case_id="energy-1",
        case_name="Energy Balance",
        control_volume=cv_e,
        boundary_fluxes=(
            BoundaryFlux(
                boundary_id="wall", mode=FluxMode.INTEGRATED, unit="W", integrated_flux=100.0
            ),
        ),
        source_terms=(
            SourceTerm(
                source_id="heater",
                mode=SourceMode.INTEGRATED,
                unit="W",
                description="Heat source",
                integrated_rate=100.0,
            ),
        ),
    )
    assert audit_conservation(c_e).classification == ResultClassification.PASS


def test_section_9_6_to_9_9_flux_source_and_units() -> None:
    # 9.6 Normal flux density: 2 * 3 = 6 kg/s
    f_norm = BoundaryFlux(
        boundary_id="b1",
        mode=FluxMode.NORMAL_DENSITY,
        unit="kg/(m^2 s)",
        normal_flux_density=2.0,
        area=3.0,
        area_unit="m^2",
    )
    val_norm, _ = integrate_boundary_flux(f_norm, "kg/s")
    assert val_norm == pytest.approx(6.0)

    # 9.7 Vector flux: (2,0,0) . (1,0,0) * 3 = +6; with (-1,0,0) -> -6
    f_vec_pos = BoundaryFlux(
        boundary_id="b2",
        mode=FluxMode.VECTOR_DENSITY,
        unit="kg/(m^2 s)",
        flux_vector=(2.0, 0.0, 0.0),
        outward_normal=(1.0, 0.0, 0.0),
        area=3.0,
        area_unit="m^2",
    )
    f_vec_neg = BoundaryFlux(
        boundary_id="b2",
        mode=FluxMode.VECTOR_DENSITY,
        unit="kg/(m^2 s)",
        flux_vector=(2.0, 0.0, 0.0),
        outward_normal=(-1.0, 0.0, 0.0),
        area=3.0,
        area_unit="m^2",
    )
    assert integrate_boundary_flux(f_vec_pos, "kg/s")[0] == pytest.approx(6.0)
    assert integrate_boundary_flux(f_vec_neg, "kg/s")[0] == pytest.approx(-6.0)

    # 9.8 Volumetric source: 4 * 2 = 8 kg/s
    s_vol = SourceTerm(
        source_id="s1",
        mode=SourceMode.VOLUMETRIC_DENSITY,
        unit="kg/(m^3 s)",
        description="Volumetric",
        source_density=4.0,
        volume=2.0,
        volume_unit="m^3",
    )
    assert integrate_source_term(s_vol, "kg/s")[0] == pytest.approx(8.0)

    # 9.9 Unit conversion: 1000 g/s == 1 kg/s
    c_conv = ConservationCase(
        case_id="mass-conv",
        case_name="Unit Conv",
        control_volume=_mass_cv(steady=True),
        boundary_fluxes=(
            BoundaryFlux(
                boundary_id="inlet", mode=FluxMode.INTEGRATED, unit="g/s", integrated_flux=-1000.0
            ),
            BoundaryFlux(
                boundary_id="outlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=1.0
            ),
        ),
        policy=ConservationPolicy(allow_unit_conversion=True, atol=1e-12),
    )
    assert audit_conservation(c_conv).classification == ResultClassification.PASS


def test_section_9_10_and_9_11_missing_evidence_and_invalid_geometry() -> None:
    # 9.10 Missing transient storage -> INCONCLUSIVE (never PASS)
    c_missing_st = ConservationCase(
        case_id="trans-no-st",
        case_name="Missing Storage",
        control_volume=_mass_cv(steady=False),
        boundary_fluxes=(
            BoundaryFlux(
                boundary_id="inlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=-1.0
            ),
            BoundaryFlux(
                boundary_id="outlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=1.0
            ),
        ),
        storage=None,
    )
    assert audit_conservation(c_missing_st).classification == ResultClassification.INCONCLUSIVE

    # Missing boundary -> INCONCLUSIVE (never PASS)
    c_missing_b = ConservationCase(
        case_id="missing-b",
        case_name="Missing Boundary",
        control_volume=_mass_cv(steady=True, boundaries=("inlet", "outlet", "wall")),
        boundary_fluxes=(
            BoundaryFlux(
                boundary_id="inlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=-1.0
            ),
            BoundaryFlux(
                boundary_id="outlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=1.0
            ),
        ),
    )
    assert audit_conservation(c_missing_b).classification == ResultClassification.INCONCLUSIVE

    # 9.11 Invalid geometry: non-positive area, non-unit normal, frame mismatch
    with pytest.raises(ContractError):
        BoundaryFlux(
            boundary_id="bad-area",
            mode=FluxMode.NORMAL_DENSITY,
            unit="kg/(m^2 s)",
            normal_flux_density=1.0,
            area=0.0,
            area_unit="m^2",
        )

    f_nonunit = BoundaryFlux(
        boundary_id="bad-norm",
        mode=FluxMode.VECTOR_DENSITY,
        unit="kg/(m^2 s)",
        flux_vector=(1.0, 0.0, 0.0),
        outward_normal=(2.0, 0.0, 0.0),
        area=1.0,
        area_unit="m^2",
    )
    with pytest.raises(ContractError, match="unit-normal tolerance"):
        integrate_boundary_flux(f_nonunit, "kg/s")

    f_frame = BoundaryFlux(
        boundary_id="bad-frame",
        mode=FluxMode.VECTOR_DENSITY,
        unit="kg/(m^2 s)",
        flux_vector=(1.0, 0.0, 0.0),
        outward_normal=(1.0, 0.0, 0.0),
        area=1.0,
        area_unit="m^2",
        coordinate_frame="global",
        normal_coordinate_frame="local",
    )
    with pytest.raises(UnsupportedVerificationError):
        integrate_boundary_flux(f_frame, "kg/s")


def test_section_10_metamorphic_and_digest_invariants() -> None:
    f1 = BoundaryFlux(
        boundary_id="inlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=-2.0
    )
    f2 = BoundaryFlux(
        boundary_id="outlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=2.0
    )
    c1 = ConservationCase(
        case_id="meta-1",
        case_name="Meta",
        control_volume=_mass_cv(steady=True),
        boundary_fluxes=(f1, f2),
    )
    c2 = ConservationCase(
        case_id="meta-1",
        case_name="Meta",
        control_volume=_mass_cv(steady=True),
        boundary_fluxes=(f2, f1),
    )
    r1 = audit_conservation(c1)
    r2 = audit_conservation(c2)
    assert r1.classification == r2.classification == ResultClassification.PASS
    assert r1.diagnostic is not None and r2.diagnostic is not None
    assert r1.diagnostic.conservation_residual == r2.diagnostic.conservation_residual

    # Tampering with flux changes evidence digest
    f2_tampered = BoundaryFlux(
        boundary_id="outlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=2.01
    )
    r_tampered = audit_conservation(
        ConservationCase(
            case_id="meta-1",
            case_name="Meta",
            control_volume=_mass_cv(steady=True),
            boundary_fluxes=(f1, f2_tampered),
        )
    )
    assert r_tampered.evidence_digest != r1.evidence_digest


def test_conservation_schema_security_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ContractError, match="Unknown key"):
        parse_conservation_case({"schema_version": "3.0", "bad_key": 1})

    rc_ex = main(["conservation", "examples", "--json"])
    assert rc_ex == EXIT_SUCCESS
    assert len(json.loads(capsys.readouterr().out)) == 5

    # Run CLI on synthetic JSON file
    case_file = tmp_path / "mass.json"
    case_file.write_text(
        json.dumps(
            {
                "schema_version": "3.0",
                "case_id": "cli-mass-1",
                "case_name": "CLI Mass",
                "control_volume": {
                    "cv_id": "cv1",
                    "conserved_quantity": {"name": "mass", "kind": "mass", "rate_unit": "kg/s"},
                    "steady_state": True,
                    "boundary_ids": ["in", "out"],
                },
                "boundary_fluxes": [
                    {
                        "boundary_id": "in",
                        "mode": "integrated",
                        "unit": "kg/s",
                        "integrated_flux": -3.0,
                    },
                    {
                        "boundary_id": "out",
                        "mode": "integrated",
                        "unit": "kg/s",
                        "integrated_flux": 3.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    assert main(["conservation", "validate", str(case_file)]) == EXIT_SUCCESS
    _ = capsys.readouterr()
    assert main(["conservation", "analyze", str(case_file), "--json"]) == EXIT_SUCCESS
    out = json.loads(capsys.readouterr().out)
    assert out["classification"] == "PASS"
    assert out["diagnostic"]["conservation_residual"] == 0.0


def test_storage_backward_difference_and_normalizations() -> None:
    # Backward difference: (20 - 10) kg / 5 s = +2 kg/s; fluxes: -5 + 3 = -2 kg/s -> R = 0
    c_bd = ConservationCase(
        case_id="bd-1",
        case_name="Backward Difference Storage",
        control_volume=_mass_cv(steady=False),
        boundary_fluxes=(
            BoundaryFlux(
                boundary_id="inlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=-5.0
            ),
            BoundaryFlux(
                boundary_id="outlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=3.0
            ),
        ),
        storage=StorageTerm(
            mode=StorageMode.BACKWARD_DIFFERENCE,
            unit="kg/s",
            definition="Finite-difference dM/dt",
            q_old=10.0,
            q_new=20.0,
            quantity_unit="kg",
            dt=5.0,
            time_unit="s",
        ),
        policy=ConservationPolicy(atol=1e-12, normalization=BalanceNormalization.SUM_ABS_TERMS),
    )
    r_bd = audit_conservation(c_bd)
    assert r_bd.classification == ResultClassification.PASS
    assert r_bd.diagnostic is not None
    assert r_bd.diagnostic.storage_rate == pytest.approx(2.0)
    assert r_bd.diagnostic.normalization_scale == pytest.approx(10.0)
    assert any(w.code == "EVVE_FINITE_DIFFERENCE_STORAGE" for w in r_bd.warnings)

    # All-zero balance -> EVVE_ZERO_NORMALIZATION_SCALE warning, PASS under atol=0
    c_zero = ConservationCase(
        case_id="zero-bal",
        case_name="All Zero Balance",
        control_volume=_mass_cv(steady=True),
        boundary_fluxes=(
            BoundaryFlux(
                boundary_id="inlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=0.0
            ),
            BoundaryFlux(
                boundary_id="outlet", mode=FluxMode.INTEGRATED, unit="kg/s", integrated_flux=0.0
            ),
        ),
        policy=ConservationPolicy(atol=0.0, normalization=BalanceNormalization.MAX_ABS_TERM),
    )
    r_zero = audit_conservation(c_zero)
    assert r_zero.classification == ResultClassification.PASS
    assert r_zero.diagnostic is not None
    assert r_zero.diagnostic.normalized_imbalance is None
    assert any(w.code == "EVVE_ZERO_NORMALIZATION_SCALE" for w in r_zero.warnings)


def test_scalar_conservation_duplicates_and_cancellation() -> None:
    cv_s = ControlVolume(
        cv_id="cv-s",
        conserved_quantity=ConservedQuantity(
            name="tracer", kind=ConservedQuantityKind.SCALAR, rate_unit="1/s"
        ),
        steady_state=True,
        boundary_ids=("in", "out"),
    )
    # High-magnitude cancellation: 1e12 - 1e12 + 0 = 0
    c_cancel = ConservationCase(
        case_id="cancel-1",
        case_name="Cancellation",
        control_volume=cv_s,
        boundary_fluxes=(
            BoundaryFlux(
                boundary_id="in", mode=FluxMode.INTEGRATED, unit="1/s", integrated_flux=-1e12
            ),
            BoundaryFlux(
                boundary_id="out", mode=FluxMode.INTEGRATED, unit="1/s", integrated_flux=1e12
            ),
        ),
        policy=ConservationPolicy(
            atol=1e-6,
            normalization=BalanceNormalization.CHARACTERISTIC_RATE,
            characteristic_rate=1e12,
        ),
    )
    r_cancel = audit_conservation(c_cancel)
    assert r_cancel.classification == ResultClassification.PASS
    assert r_cancel.diagnostic is not None
    assert r_cancel.diagnostic.normalized_imbalance == 0.0

    # Duplicate boundary ID -> ERROR
    c_dup = ConservationCase(
        case_id="dup-b",
        case_name="Dup Boundary",
        control_volume=cv_s,
        boundary_fluxes=(
            BoundaryFlux(
                boundary_id="in", mode=FluxMode.INTEGRATED, unit="1/s", integrated_flux=-1.0
            ),
            BoundaryFlux(
                boundary_id="in", mode=FluxMode.INTEGRATED, unit="1/s", integrated_flux=1.0
            ),
        ),
    )
    r_dup = audit_conservation(c_dup)
    assert r_dup.classification == ResultClassification.ERROR
    assert r_dup.error_code == "EVVE_INVALID_CONTRACT"
