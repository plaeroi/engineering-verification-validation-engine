"""Control-volume conservation auditing and physical consistency for EVVE v0.3.0."""

from __future__ import annotations

import math

from evve.contracts.conservation import (
    BalanceNormalization,
    BoundaryFlux,
    ConservationCase,
    ConservationDiagnostic,
    ConservationResult,
    ConservedQuantityKind,
    ControlVolume,
    FluxMode,
    PhysicalConsistencyResult,
    SourceMode,
    SourceTerm,
    StorageMode,
    StorageTerm,
)
from evve.contracts.convergence import NumericalAssumption, VerificationWarning
from evve.contracts.evidence import EVIDENCE_SCHEMA_VERSION_V3
from evve.contracts.results import ResultClassification
from evve.core.validation import convert_scalar, get_unit_spec, validate_unit_compatibility
from evve.evidence.hashing import sha256_canonical
from evve.exceptions import (
    ContractError,
    EVVEError,
    UnitMismatchError,
    UnsupportedVerificationError,
)

_FLUX_DENSITY_TO_RATE_DIM: dict[str, tuple[str, str]] = {
    "mass_flux_density": ("mass_flow_rate", "kg/s"),
    "energy_flux_density": ("energy_flow_rate", "W"),
    "scalar_flux_density": ("scalar_rate", "1/s"),
}

_SOURCE_DENSITY_TO_RATE_DIM: dict[str, tuple[str, str]] = {
    "mass_source_density": ("mass_flow_rate", "kg/s"),
    "energy_source_density": ("energy_flow_rate", "W"),
    "scalar_source_density": ("scalar_rate", "1/s"),
}

_QUANTITY_TO_RATE_DIM: dict[str, tuple[str, str]] = {
    "mass": ("mass_flow_rate", "kg/s"),
    "energy": ("energy_flow_rate", "W"),
    "dimensionless": ("scalar_rate", "1/s"),
}

_KIND_TO_RATE_DIM: dict[ConservedQuantityKind, str] = {
    ConservedQuantityKind.MASS: "mass_flow_rate",
    ConservedQuantityKind.ENERGY: "energy_flow_rate",
}


def validate_control_volume(cv: ControlVolume) -> None:
    """Validate dimensional consistency of a ControlVolume definition."""
    rate_spec = get_unit_spec(cv.conserved_quantity.rate_unit)
    expected_dim = _KIND_TO_RATE_DIM.get(cv.conserved_quantity.kind)
    if expected_dim is not None and rate_spec.dimension != expected_dim:
        raise UnitMismatchError(
            f"ConservedQuantity '{cv.conserved_quantity.name}' "
            f"({cv.conserved_quantity.kind.value}) "
            f"requires rate unit of dimension {expected_dim!r}, "
            f"got {cv.conserved_quantity.rate_unit!r} "
            f"({rate_spec.dimension})."
        )
    if cv.volume_unit is not None:
        vol_spec = get_unit_spec(cv.volume_unit)
        if vol_spec.dimension != "volume":
            raise UnitMismatchError(
                f"ControlVolume.volume_unit must have dimension 'volume', got {cv.volume_unit!r}."
            )


def integrate_boundary_flux(
    flux: BoundaryFlux,
    target_rate_unit: str,
    *,
    allow_unit_conversion: bool = False,
    normal_unit_tol: float = 1e-6,
    cv_frame: str | None = None,
) -> tuple[float, list[str]]:
    """Integrate a single BoundaryFlux into ``target_rate_unit`` using outward-positive
    convention.
    """
    conversions: list[str] = []
    target_spec = get_unit_spec(target_rate_unit)

    if flux.mode == FluxMode.INTEGRATED:
        assert flux.integrated_flux is not None
        needs_conv = validate_unit_compatibility(
            flux.unit,
            target_rate_unit,
            allow_conversion=allow_unit_conversion,
            role=f"boundary:{flux.boundary_id}",
        )
        val = (
            convert_scalar(flux.integrated_flux, flux.unit, target_rate_unit)
            if needs_conv
            else flux.integrated_flux
        )
        if needs_conv:
            conversions.append(f"{flux.boundary_id}: {flux.unit} -> {target_rate_unit}")
        return val, conversions

    # Density modes require area and flux-density -> rate conversion
    assert flux.area is not None and flux.area_unit is not None
    flux_spec = get_unit_spec(flux.unit)
    area_spec = get_unit_spec(flux.area_unit)
    if area_spec.dimension != "area":
        raise UnitMismatchError(
            f"Boundary '{flux.boundary_id}' area_unit {flux.area_unit!r} is not an area unit."
        )
    if flux_spec.dimension not in _FLUX_DENSITY_TO_RATE_DIM:
        raise UnitMismatchError(
            f"Boundary '{flux.boundary_id}' unit {flux.unit!r} "
            f"is not a supported flux-density unit."
        )
    rate_dim, base_rate_unit = _FLUX_DENSITY_TO_RATE_DIM[flux_spec.dimension]
    if rate_dim != target_spec.dimension:
        raise UnitMismatchError(
            f"Boundary '{flux.boundary_id}' flux density ({rate_dim}) is incompatible "
            f"with target rate unit {target_rate_unit!r} ({target_spec.dimension})."
        )

    area_si = flux.area * area_spec.scale_to_base
    if area_spec.scale_to_base != 1.0:
        if not allow_unit_conversion:
            raise UnitMismatchError(
                f"Boundary '{flux.boundary_id}' area_unit "
                f"{flux.area_unit!r} requires unit conversion "
                "and allow_unit_conversion is False."
            )
        conversions.append(f"{flux.boundary_id}.area: {flux.area_unit} -> m^2")

    if flux.mode == FluxMode.NORMAL_DENSITY:
        assert flux.normal_flux_density is not None
        density_si = flux.normal_flux_density * flux_spec.scale_to_base
    else:
        # VECTOR_DENSITY
        assert flux.flux_vector is not None and flux.outward_normal is not None
        if (
            flux.coordinate_frame is not None
            and flux.normal_coordinate_frame is not None
            and flux.coordinate_frame != flux.normal_coordinate_frame
        ):
            raise UnsupportedVerificationError(
                f"Boundary '{flux.boundary_id}' flux_vector frame ({flux.coordinate_frame!r}) "
                f"differs from outward_normal frame ({flux.normal_coordinate_frame!r})."
            )
        if (
            cv_frame is not None
            and flux.coordinate_frame is not None
            and flux.coordinate_frame != cv_frame
        ):
            raise UnsupportedVerificationError(
                f"Boundary '{flux.boundary_id}' frame ({flux.coordinate_frame!r}) "
                f"differs from control-volume frame ({cv_frame!r})."
            )
        norm_len = math.sqrt(math.fsum(n * n for n in flux.outward_normal))
        if abs(norm_len - 1.0) > normal_unit_tol:
            raise ContractError(
                f"Boundary '{flux.boundary_id}' outward_normal has magnitude {norm_len:.6g}, "
                f"violating unit-normal tolerance ({normal_unit_tol})."
            )
        normal_flux = math.fsum(
            f * n for f, n in zip(flux.flux_vector, flux.outward_normal, strict=True)
        )
        density_si = normal_flux * flux_spec.scale_to_base

    rate_si = density_si * area_si
    if base_rate_unit != target_rate_unit:
        if not allow_unit_conversion and flux_spec.scale_to_base != target_spec.scale_to_base:
            raise UnitMismatchError(
                f"Integrated flux unit {base_rate_unit!r} differs from target {target_rate_unit!r} "
                "and allow_unit_conversion is False."
            )
        val = convert_scalar(rate_si, base_rate_unit, target_rate_unit)
        if base_rate_unit != target_rate_unit:
            conversions.append(f"{flux.boundary_id}: {base_rate_unit} -> {target_rate_unit}")
    else:
        val = rate_si
    return val, conversions


def integrate_source_term(
    source: SourceTerm,
    target_rate_unit: str,
    *,
    cv_volume: float | None = None,
    cv_volume_unit: str | None = None,
    allow_unit_conversion: bool = False,
) -> tuple[float, list[str]]:
    """Integrate a single SourceTerm into ``target_rate_unit``."""
    conversions: list[str] = []
    target_spec = get_unit_spec(target_rate_unit)

    if source.mode == SourceMode.INTEGRATED:
        assert source.integrated_rate is not None
        needs_conv = validate_unit_compatibility(
            source.unit,
            target_rate_unit,
            allow_conversion=allow_unit_conversion,
            role=f"source:{source.source_id}",
        )
        val = (
            convert_scalar(source.integrated_rate, source.unit, target_rate_unit)
            if needs_conv
            else source.integrated_rate
        )
        if needs_conv:
            conversions.append(f"{source.source_id}: {source.unit} -> {target_rate_unit}")
        return val, conversions

    # VOLUMETRIC_DENSITY
    assert source.source_density is not None
    vol = source.volume if source.volume is not None else cv_volume
    vol_unit = source.volume_unit if source.volume_unit is not None else cv_volume_unit
    if vol is None or vol_unit is None:
        raise ContractError(
            f"SourceTerm '{source.source_id}' in volumetric_density "
            f"mode requires volume and volume_unit."
        )

    src_spec = get_unit_spec(source.unit)
    vol_spec = get_unit_spec(vol_unit)
    if vol_spec.dimension != "volume":
        raise UnitMismatchError(
            f"Source '{source.source_id}' volume_unit {vol_unit!r} is not a volume unit."
        )
    if src_spec.dimension not in _SOURCE_DENSITY_TO_RATE_DIM:
        raise UnitMismatchError(
            f"Source '{source.source_id}' unit {source.unit!r} "
            f"is not a supported source-density unit."
        )
    rate_dim, base_rate_unit = _SOURCE_DENSITY_TO_RATE_DIM[src_spec.dimension]
    if rate_dim != target_spec.dimension:
        raise UnitMismatchError(
            f"Source '{source.source_id}' density ({rate_dim}) is incompatible "
            f"with target rate unit {target_rate_unit!r} ({target_spec.dimension})."
        )

    vol_si = vol * vol_spec.scale_to_base
    if vol_spec.scale_to_base != 1.0:
        if not allow_unit_conversion:
            raise UnitMismatchError(
                f"Source '{source.source_id}' volume_unit {vol_unit!r} requires unit conversion."
            )
        conversions.append(f"{source.source_id}.volume: {vol_unit} -> m^3")

    rate_si = (source.source_density * src_spec.scale_to_base) * vol_si
    if base_rate_unit != target_rate_unit:
        if not allow_unit_conversion and src_spec.scale_to_base != target_spec.scale_to_base:
            raise UnitMismatchError(
                f"Integrated source unit {base_rate_unit!r} "
                f"differs from target {target_rate_unit!r}."
            )
        val = convert_scalar(rate_si, base_rate_unit, target_rate_unit)
        conversions.append(f"{source.source_id}: {base_rate_unit} -> {target_rate_unit}")
    else:
        val = rate_si
    return val, conversions


def _compute_storage_rate(
    storage: StorageTerm | None,
    steady_state: bool,
    target_rate_unit: str,
    *,
    allow_unit_conversion: bool,
) -> tuple[float, list[str], list[VerificationWarning]]:
    conversions: list[str] = []
    warnings: list[VerificationWarning] = []

    if storage is None:
        if steady_state:
            return 0.0, conversions, warnings
        raise ContractError(
            "Transient conservation case requires an "
            "explicit StorageTerm; missing storage is invalid."
        )

    if steady_state and storage.mode != StorageMode.STEADY_ZERO:
        raise ContractError(
            f"Steady-state control volume cannot use storage mode {storage.mode.value!r}."
        )

    if storage.mode == StorageMode.STEADY_ZERO:
        return 0.0, conversions, warnings

    if storage.mode == StorageMode.EXPLICIT_RATE:
        assert storage.storage_rate is not None
        needs_conv = validate_unit_compatibility(
            storage.unit,
            target_rate_unit,
            allow_conversion=allow_unit_conversion,
            role="storage",
        )
        val = (
            convert_scalar(storage.storage_rate, storage.unit, target_rate_unit)
            if needs_conv
            else storage.storage_rate
        )
        if needs_conv:
            conversions.append(f"storage: {storage.unit} -> {target_rate_unit}")
        return val, conversions, warnings

    # BACKWARD_DIFFERENCE: (Q_new - Q_old) / dt
    assert (
        storage.q_old is not None
        and storage.q_new is not None
        and storage.quantity_unit is not None
        and storage.dt is not None
        and storage.time_unit is not None
    )
    q_spec = get_unit_spec(storage.quantity_unit)
    t_spec = get_unit_spec(storage.time_unit)
    target_spec = get_unit_spec(target_rate_unit)
    if t_spec.dimension != "time":
        raise UnitMismatchError(
            f"StorageTerm.time_unit must have dimension 'time', got {storage.time_unit!r}."
        )
    if q_spec.dimension not in _QUANTITY_TO_RATE_DIM:
        raise UnitMismatchError(
            f"StorageTerm.quantity_unit {storage.quantity_unit!r} cannot be differentiated to rate."
        )
    rate_dim, base_rate_unit = _QUANTITY_TO_RATE_DIM[q_spec.dimension]
    if rate_dim != target_spec.dimension:
        raise UnitMismatchError(
            f"Storage quantity dimension ({rate_dim}) incompatible with {target_rate_unit!r}."
        )

    dq_si = (storage.q_new - storage.q_old) * q_spec.scale_to_base
    dt_si = storage.dt * t_spec.scale_to_base
    rate_si = dq_si / dt_si

    if base_rate_unit != target_rate_unit:
        if not allow_unit_conversion and q_spec.scale_to_base != target_spec.scale_to_base:
            raise UnitMismatchError(
                f"Backward-difference storage unit {base_rate_unit!r} "
                f"differs from {target_rate_unit!r}."
            )
        val = convert_scalar(rate_si, base_rate_unit, target_rate_unit)
        conversions.append(f"storage: {base_rate_unit} -> {target_rate_unit}")
    else:
        val = rate_si

    warnings.append(
        VerificationWarning(
            code="EVVE_FINITE_DIFFERENCE_STORAGE",
            message=(
                "Transient storage rate estimated via first-order backward difference "
                "(Q_new - Q_old) / dt; subject to temporal truncation error."
            ),
        )
    )
    return val, conversions, warnings


def check_physical_consistency(case: ConservationCase) -> PhysicalConsistencyResult:
    """Perform physical, geometric, and completeness consistency checks."""
    checks_passed: list[str] = []
    issues: list[str] = []
    warnings: list[VerificationWarning] = []

    validate_control_volume(case.control_volume)
    checks_passed.append("control_volume_dimensions")

    flux_ids = [f.boundary_id for f in case.boundary_fluxes]
    if len(set(flux_ids)) != len(flux_ids):
        issues.append("Duplicate boundary_id entries detected in boundary_fluxes.")
    else:
        checks_passed.append("unique_boundary_flux_ids")

    declared_set = set(case.control_volume.boundary_ids)
    supplied_set = set(flux_ids)
    missing = sorted(declared_set - supplied_set)
    unexpected = sorted(supplied_set - declared_set)

    if unexpected:
        issues.append(f"Unexpected boundary_id(s) not in control_volume: {unexpected}.")
    else:
        checks_passed.append("no_unexpected_boundaries")

    if missing:
        warnings.append(
            VerificationWarning(
                code="EVVE_MISSING_BOUNDARIES",
                message=f"Missing boundary flux contribution(s): {missing}.",
            )
        )
    else:
        checks_passed.append("complete_boundary_coverage")

    src_ids = [s.source_id for s in case.source_terms]
    if len(set(src_ids)) != len(src_ids):
        issues.append("Duplicate source_id entries detected in source_terms.")
    else:
        checks_passed.append("unique_source_ids")

    if not case.control_volume.steady_state and case.storage is None:
        warnings.append(
            VerificationWarning(
                code="EVVE_MISSING_TRANSIENT_STORAGE",
                message="Transient control volume is missing StorageTerm.",
            )
        )
    else:
        checks_passed.append("storage_state_declared")

    return PhysicalConsistencyResult(
        consistent=(len(issues) == 0),
        checks_passed=tuple(checks_passed),
        issues=tuple(issues),
        warnings=tuple(warnings),
    )


def audit_conservation(case: ConservationCase) -> ConservationResult:
    """Audit integral control-volume conservation balance deterministically."""
    cv = case.control_volume
    rate_unit = cv.conserved_quantity.rate_unit

    try:
        consistency = check_physical_consistency(case)
        if not consistency.consistent:
            raise ContractError("; ".join(consistency.issues))

        declared_set = set(cv.boundary_ids)
        supplied_set = {f.boundary_id for f in case.boundary_fluxes}
        missing_boundaries = tuple(sorted(declared_set - supplied_set))

        all_warnings: list[VerificationWarning] = list(consistency.warnings)
        all_conversions: list[str] = []

        if missing_boundaries and case.policy.require_all_boundaries:
            payload: dict[str, object] = {
                "case_id": case.case_id,
                "classification": ResultClassification.INCONCLUSIVE.value,
                "missing_boundaries": list(missing_boundaries),
            }
            return ConservationResult(
                case_id=case.case_id,
                case_name=case.case_name,
                conserved_quantity=cv.conserved_quantity.name,
                cv_id=cv.cv_id,
                steady_state=cv.steady_state,
                rate_unit=rate_unit,
                classification=ResultClassification.INCONCLUSIVE,
                diagnostic=None,
                consistency=consistency,
                warnings=tuple(all_warnings),
                evidence_digest=sha256_canonical(payload),
            )

        if not cv.steady_state and case.storage is None:
            payload = {
                "case_id": case.case_id,
                "classification": ResultClassification.INCONCLUSIVE.value,
                "reason": "missing_transient_storage",
            }
            return ConservationResult(
                case_id=case.case_id,
                case_name=case.case_name,
                conserved_quantity=cv.conserved_quantity.name,
                cv_id=cv.cv_id,
                steady_state=cv.steady_state,
                rate_unit=rate_unit,
                classification=ResultClassification.INCONCLUSIVE,
                diagnostic=None,
                consistency=consistency,
                warnings=tuple(all_warnings),
                evidence_digest=sha256_canonical(payload),
            )

        storage_rate, st_conv, st_warn = _compute_storage_rate(
            case.storage,
            cv.steady_state,
            rate_unit,
            allow_unit_conversion=case.policy.allow_unit_conversion,
        )
        all_conversions.extend(st_conv)
        all_warnings.extend(st_warn)

        flux_vals: list[float] = []
        for f in case.boundary_fluxes:
            val, f_conv = integrate_boundary_flux(
                f,
                rate_unit,
                allow_unit_conversion=case.policy.allow_unit_conversion,
                normal_unit_tol=case.policy.normal_unit_tol,
                cv_frame=cv.coordinate_frame,
            )
            flux_vals.append(val)
            all_conversions.extend(f_conv)

        src_vals: list[float] = []
        for s in case.source_terms:
            val, s_conv = integrate_source_term(
                s,
                rate_unit,
                cv_volume=cv.volume,
                cv_volume_unit=cv.volume_unit,
                allow_unit_conversion=case.policy.allow_unit_conversion,
            )
            src_vals.append(val)
            all_conversions.extend(s_conv)

        total_outward = math.fsum(v for v in flux_vals if v > 0.0)
        total_inward = math.fsum(-v for v in flux_vals if v < 0.0)
        net_flux = math.fsum(flux_vals)

        total_pos_src = math.fsum(v for v in src_vals if v > 0.0)
        total_neg_src = math.fsum(-v for v in src_vals if v < 0.0)
        net_source = math.fsum(src_vals)

        # R = storage_rate + net_outward_flux - net_source_rate
        residual = math.fsum([storage_rate, net_flux, -net_source])
        abs_imbalance = abs(residual)

        all_terms_abs = (
            [abs(storage_rate)] + [abs(v) for v in flux_vals] + [abs(v) for v in src_vals]
        )
        norm_mode = case.policy.normalization
        norm_scale: float | None = None
        if norm_mode == BalanceNormalization.MAX_ABS_TERM:
            norm_scale = max(all_terms_abs) if all_terms_abs else 0.0
        elif norm_mode == BalanceNormalization.SUM_ABS_TERMS:
            norm_scale = math.fsum(all_terms_abs)
        elif norm_mode == BalanceNormalization.CHARACTERISTIC_RATE:
            norm_scale = case.policy.characteristic_rate

        norm_imbalance: float | None = None
        if norm_scale is not None and norm_scale > 0.0:
            norm_imbalance = abs_imbalance / norm_scale
        elif norm_mode != BalanceNormalization.NONE and norm_scale == 0.0:
            all_warnings.append(
                VerificationWarning(
                    code="EVVE_ZERO_NORMALIZATION_SCALE",
                    message="All conservation terms are zero; normalized imbalance is omitted.",
                )
            )

        scale_for_tol = norm_scale if norm_scale is not None else 0.0
        bound = case.policy.atol + case.policy.rtol * scale_for_tol
        classification = (
            ResultClassification.PASS if abs_imbalance <= bound else ResultClassification.FAIL
        )

        diagnostic = ConservationDiagnostic(
            storage_rate=storage_rate,
            total_outward_flux=total_outward,
            total_inward_flux=total_inward,
            net_boundary_flux=net_flux,
            total_positive_source=total_pos_src,
            total_negative_source=total_neg_src,
            net_source_rate=net_source,
            conservation_residual=residual,
            absolute_imbalance=abs_imbalance,
            normalization_scale=norm_scale,
            normalized_imbalance=norm_imbalance,
            boundary_count=len(case.boundary_fluxes),
            source_count=len(case.source_terms),
            missing_boundaries=missing_boundaries,
            unit_conversions=tuple(all_conversions),
        )

        assumptions = [
            NumericalAssumption(
                assumption_id="sign_convention",
                statement=(
                    "Outward boundary flux positive, inward negative; "
                    "R = storage + net_outward_flux - net_source."
                ),
            ),
            NumericalAssumption(
                assumption_id="algebraic_closure_only",
                statement=(
                    "Algebraic closure verifies supplied balance terms; it does not "
                    "establish physical model completeness or experimental validation."
                ),
            ),
        ]
        if cv.steady_state:
            assumptions.append(
                NumericalAssumption(
                    assumption_id="steady_state_assumption",
                    statement="Steady-state declared: storage_rate = 0.",
                )
            )

        payload = {
            "schema_version": EVIDENCE_SCHEMA_VERSION_V3,
            "case_id": case.case_id,
            "cv_id": cv.cv_id,
            "conserved_quantity": cv.conserved_quantity.name,
            "rate_unit": rate_unit,
            "classification": classification.value,
            "diagnostic": diagnostic.to_dict(),
        }

        return ConservationResult(
            case_id=case.case_id,
            case_name=case.case_name,
            conserved_quantity=cv.conserved_quantity.name,
            cv_id=cv.cv_id,
            steady_state=cv.steady_state,
            rate_unit=rate_unit,
            classification=classification,
            diagnostic=diagnostic,
            consistency=consistency,
            assumptions=tuple(assumptions),
            warnings=tuple(all_warnings),
            evidence_digest=sha256_canonical(payload),
        )
    except UnsupportedVerificationError as exc:
        return ConservationResult(
            case_id=case.case_id,
            case_name=case.case_name,
            conserved_quantity=cv.conserved_quantity.name,
            cv_id=cv.cv_id,
            steady_state=cv.steady_state,
            rate_unit=rate_unit,
            classification=ResultClassification.UNSUPPORTED,
            diagnostic=None,
            consistency=None,
            error_code=exc.code,
            error_message=exc.message,
        )
    except EVVEError as exc:
        return ConservationResult(
            case_id=case.case_id,
            case_name=case.case_name,
            conserved_quantity=cv.conserved_quantity.name,
            cv_id=cv.cv_id,
            steady_state=cv.steady_state,
            rate_unit=rate_unit,
            classification=ResultClassification.ERROR,
            diagnostic=None,
            consistency=None,
            error_code=exc.code,
            error_message=exc.message,
        )
