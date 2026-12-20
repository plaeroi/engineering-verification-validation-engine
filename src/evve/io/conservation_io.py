"""Strict versioned JSON input parser for EVVE v0.3.0 conservation cases."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from evve.contracts.conservation import (
    BalanceNormalization,
    BoundaryFlux,
    ConservationCase,
    ConservationPolicy,
    ConservedQuantity,
    ConservedQuantityKind,
    ControlVolume,
    FluxMode,
    SourceMode,
    SourceTerm,
    StorageMode,
    StorageTerm,
)
from evve.exceptions import ContractError
from evve.io.safety import safe_read_json_file

CONSERVATION_SCHEMA_VERSION: str = "3.0"

_ROOT_KEYS = frozenset(
    {
        "schema_version",
        "case_id",
        "case_name",
        "description",
        "control_volume",
        "boundary_fluxes",
        "source_terms",
        "storage",
        "policy",
        "extensions",
    }
)
_CV_KEYS = frozenset(
    {
        "cv_id",
        "conserved_quantity",
        "steady_state",
        "boundary_ids",
        "volume",
        "volume_unit",
        "coordinate_frame",
        "metadata",
        "provenance",
    }
)
_CQ_KEYS = frozenset({"name", "kind", "rate_unit", "quantity_unit", "description"})
_FLUX_KEYS = frozenset(
    {
        "boundary_id",
        "mode",
        "unit",
        "orientation_convention",
        "integrated_flux",
        "normal_flux_density",
        "flux_vector",
        "outward_normal",
        "area",
        "area_unit",
        "coordinate_frame",
        "normal_coordinate_frame",
        "provenance",
    }
)
_SOURCE_KEYS = frozenset(
    {
        "source_id",
        "mode",
        "unit",
        "description",
        "integrated_rate",
        "source_density",
        "volume",
        "volume_unit",
        "provenance",
    }
)
_STORAGE_KEYS = frozenset(
    {
        "mode",
        "unit",
        "definition",
        "storage_rate",
        "q_old",
        "q_new",
        "quantity_unit",
        "dt",
        "time_unit",
        "provenance",
    }
)
_POLICY_KEYS = frozenset(
    {
        "atol",
        "rtol",
        "normalization",
        "characteristic_rate",
        "allow_unit_conversion",
        "require_all_boundaries",
        "normal_unit_tol",
    }
)


def _check_keys(obj: Any, allowed: frozenset[str], context: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ContractError(f"{context} must be a JSON object, got {type(obj).__name__}.")
    unknown = sorted(set(obj.keys()) - allowed)
    if unknown:
        raise ContractError(
            f"Unknown key(s) in {context}: {unknown}.",
            details={"context": context, "unknown_keys": unknown},
        )
    return obj


def parse_conservation_case(data: Any) -> ConservationCase:
    """Parse and strictly validate a schema 3.0 conservation case dictionary."""
    root = _check_keys(data, _ROOT_KEYS, "conservation_root")
    sv = root.get("schema_version")
    if sv != CONSERVATION_SCHEMA_VERSION:
        raise ContractError(
            f"Unsupported conservation schema_version: {sv!r} "
            f"(expected {CONSERVATION_SCHEMA_VERSION!r}).",
            details={"schema_version": sv},
        )
    for req in ("case_id", "case_name", "control_volume", "boundary_fluxes"):
        if req not in root:
            raise ContractError(f"conservation case missing required field '{req}'.")

    cv_obj = _check_keys(root["control_volume"], _CV_KEYS, "control_volume")
    for req in ("cv_id", "conserved_quantity", "steady_state", "boundary_ids"):
        if req not in cv_obj:
            raise ContractError(f"control_volume missing required field '{req}'.")

    cq_obj = _check_keys(cv_obj["conserved_quantity"], _CQ_KEYS, "conserved_quantity")
    for req in ("name", "kind", "rate_unit"):
        if req not in cq_obj:
            raise ContractError(f"conserved_quantity missing required field '{req}'.")
    cq = ConservedQuantity(
        name=cq_obj["name"],
        kind=ConservedQuantityKind(cq_obj["kind"]),
        rate_unit=cq_obj["rate_unit"],
        quantity_unit=cq_obj.get("quantity_unit"),
        description=cq_obj.get("description"),
    )

    cv = ControlVolume(
        cv_id=cv_obj["cv_id"],
        conserved_quantity=cq,
        steady_state=cv_obj["steady_state"],
        boundary_ids=tuple(cv_obj["boundary_ids"]),
        volume=cv_obj.get("volume"),
        volume_unit=cv_obj.get("volume_unit"),
        coordinate_frame=cv_obj.get("coordinate_frame"),
        metadata=cv_obj.get("metadata", {}),
        provenance=cv_obj.get("provenance"),
    )

    raw_fluxes = root["boundary_fluxes"]
    if not isinstance(raw_fluxes, list):
        raise ContractError("boundary_fluxes must be a list.")
    fluxes: list[BoundaryFlux] = []
    for idx, item in enumerate(raw_fluxes):
        f_obj = _check_keys(item, _FLUX_KEYS, f"boundary_fluxes[{idx}]")
        for req in ("boundary_id", "mode", "unit"):
            if req not in f_obj:
                raise ContractError(f"boundary_fluxes[{idx}] missing required field '{req}'.")
        fluxes.append(
            BoundaryFlux(
                boundary_id=f_obj["boundary_id"],
                mode=FluxMode(f_obj["mode"]),
                unit=f_obj["unit"],
                orientation_convention=f_obj.get("orientation_convention", "outward_positive"),
                integrated_flux=f_obj.get("integrated_flux"),
                normal_flux_density=f_obj.get("normal_flux_density"),
                flux_vector=tuple(f_obj["flux_vector"])
                if f_obj.get("flux_vector") is not None
                else None,
                outward_normal=(
                    tuple(f_obj["outward_normal"])
                    if f_obj.get("outward_normal") is not None
                    else None
                ),
                area=f_obj.get("area"),
                area_unit=f_obj.get("area_unit"),
                coordinate_frame=f_obj.get("coordinate_frame"),
                normal_coordinate_frame=f_obj.get("normal_coordinate_frame"),
                provenance=f_obj.get("provenance"),
            )
        )

    raw_sources = root.get("source_terms", [])
    if not isinstance(raw_sources, list):
        raise ContractError("source_terms must be a list.")
    sources: list[SourceTerm] = []
    for idx, item in enumerate(raw_sources):
        s_obj = _check_keys(item, _SOURCE_KEYS, f"source_terms[{idx}]")
        for req in ("source_id", "mode", "unit", "description"):
            if req not in s_obj:
                raise ContractError(f"source_terms[{idx}] missing required field '{req}'.")
        sources.append(
            SourceTerm(
                source_id=s_obj["source_id"],
                mode=SourceMode(s_obj["mode"]),
                unit=s_obj["unit"],
                description=s_obj["description"],
                integrated_rate=s_obj.get("integrated_rate"),
                source_density=s_obj.get("source_density"),
                volume=s_obj.get("volume"),
                volume_unit=s_obj.get("volume_unit"),
                provenance=s_obj.get("provenance"),
            )
        )

    storage: StorageTerm | None = None
    if root.get("storage") is not None:
        st_obj = _check_keys(root["storage"], _STORAGE_KEYS, "storage")
        for req in ("mode", "unit", "definition"):
            if req not in st_obj:
                raise ContractError(f"storage missing required field '{req}'.")
        storage = StorageTerm(
            mode=StorageMode(st_obj["mode"]),
            unit=st_obj["unit"],
            definition=st_obj["definition"],
            storage_rate=st_obj.get("storage_rate"),
            q_old=st_obj.get("q_old"),
            q_new=st_obj.get("q_new"),
            quantity_unit=st_obj.get("quantity_unit"),
            dt=st_obj.get("dt"),
            time_unit=st_obj.get("time_unit"),
            provenance=st_obj.get("provenance"),
        )

    p_obj = _check_keys(root.get("policy", {}), _POLICY_KEYS, "policy")
    policy = ConservationPolicy(
        atol=p_obj.get("atol", 0.0),
        rtol=p_obj.get("rtol", 0.0),
        normalization=BalanceNormalization(
            p_obj.get("normalization", BalanceNormalization.MAX_ABS_TERM.value)
        ),
        characteristic_rate=p_obj.get("characteristic_rate"),
        allow_unit_conversion=bool(p_obj.get("allow_unit_conversion", False)),
        require_all_boundaries=bool(p_obj.get("require_all_boundaries", True)),
        normal_unit_tol=p_obj.get("normal_unit_tol", 1e-6),
    )

    return ConservationCase(
        case_id=root["case_id"],
        case_name=root["case_name"],
        control_volume=cv,
        boundary_fluxes=tuple(fluxes),
        source_terms=tuple(sources),
        storage=storage,
        policy=policy,
        description=root.get("description"),
    )


def load_conservation_case(path: Path, *, base_dir: Path | None = None) -> ConservationCase:
    """Safely read and parse a schema 3.0 conservation case JSON file."""
    return parse_conservation_case(safe_read_json_file(path, base_dir=base_dir))
