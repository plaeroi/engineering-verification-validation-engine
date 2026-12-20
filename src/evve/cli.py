"""Command-line interface for Engineering Verification & Validation Engine (EVVE)."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Sequence
from pathlib import Path

from evve.contracts.results import ResultClassification
from evve.core.conservation import audit_conservation, check_physical_consistency
from evve.core.convergence import analyze_residual_history
from evve.core.engine import EVVE_VERSION, verify_case
from evve.core.experimental_validation import validate_experimental_case
from evve.core.grid import verify_refinement_study
from evve.core.monte_carlo import compare_uncertainty_methods, run_monte_carlo
from evve.core.time_series import analyze_time_series_uncertainty
from evve.core.uncertainty import (
    combine_uncertainties,
    evaluate_type_a_uncertainty,
    propagate_uncertainty,
)
from evve.core.validation import SUPPORTED_UNITS
from evve.evidence.store import EvidenceStore
from evve.exceptions import EVVEError, UnsupportedVerificationError
from evve.io.conservation_io import load_conservation_case
from evve.io.convergence_io import load_convergence_input, load_refinement_study
from evve.io.json_io import get_case_json_schema, load_verification_case
from evve.io.phase5_io import load_monte_carlo_input, load_time_series_input
from evve.io.safety import atomic_write_text
from evve.io.validation_io import (
    load_budget_input,
    load_propagation_input,
    load_type_a_input,
    load_validation_case,
)
from evve.references.registry import DEFAULT_REGISTRY
from evve.reporting.conservation_report import (
    format_conservation_json,
    format_conservation_text,
)
from evve.reporting.convergence_report import (
    format_convergence_json,
    format_convergence_text,
    format_grid_json,
    format_grid_text,
)
from evve.reporting.json_report import format_json_report
from evve.reporting.phase5_report import (
    format_monte_carlo_json,
    format_monte_carlo_text,
    format_time_series_json,
    format_time_series_text,
    method_comparison_to_dict,
)
from evve.reporting.text_report import format_text_report
from evve.reporting.validation_report import (
    format_budget_text,
    format_propagation_text,
    format_type_a_text,
    format_validation_json,
    format_validation_text,
)

EXIT_SUCCESS = 0
EXIT_VERIFICATION_FAIL = 1
EXIT_INCONCLUSIVE = 2
EXIT_UNSUPPORTED = 3
EXIT_INVALID_INPUT = 4
EXIT_OPERATIONAL_ERROR = 5

_CLASSIFICATION_EXIT_CODES: dict[ResultClassification, int] = {
    ResultClassification.PASS: EXIT_SUCCESS,
    ResultClassification.FAIL: EXIT_VERIFICATION_FAIL,
    ResultClassification.INCONCLUSIVE: EXIT_INCONCLUSIVE,
    ResultClassification.UNSUPPORTED: EXIT_UNSUPPORTED,
    ResultClassification.ERROR: EXIT_INVALID_INPUT,
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evve",
        description="Engineering Verification & Validation Engine (EVVE) CLI.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"evve {EVVE_VERSION}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # references
    ref_parser = subparsers.add_parser("references", help="Inspect analytical references.")
    ref_sub = ref_parser.add_subparsers(dest="ref_command", required=True)

    ref_list = ref_sub.add_parser("list", help="List available analytical references.")
    ref_list.add_argument("--json", action="store_true", help="Output deterministic JSON.")

    ref_inspect = ref_sub.add_parser("inspect", help="Inspect a registered analytical reference.")
    ref_inspect.add_argument("reference_id", help="Reference identifier.")
    ref_inspect.add_argument("--json", action="store_true", help="Output deterministic JSON.")

    # verify
    verify_parser = subparsers.add_parser("verify", help="Execute a verification case JSON file.")
    verify_parser.add_argument("case_path", type=Path, help="Path to verification case JSON.")
    verify_parser.add_argument("--json", action="store_true", help="Output deterministic JSON.")
    verify_parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=None,
        help="Optional directory to persist verified evidence JSON.",
    )
    verify_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to atomically write report output.",
    )

    # evidence
    ev_parser = subparsers.add_parser("evidence", help="Verify evidence records.")
    ev_sub = ev_parser.add_subparsers(dest="ev_command", required=True)
    ev_verify = ev_sub.add_parser("verify", help="Verify an evidence JSON file's SHA-256 digest.")
    ev_verify.add_argument("evidence_path", type=Path, help="Path to evidence JSON file.")
    ev_verify.add_argument("--json", action="store_true", help="Output deterministic JSON.")

    # schema
    schema_parser = subparsers.add_parser("schema", help="Inspect EVVE JSON schemas.")
    schema_sub = schema_parser.add_subparsers(dest="schema_command", required=True)
    schema_sub.add_parser("show", help="Print the verification case JSON schema.")

    # doctor
    doctor_parser = subparsers.add_parser("doctor", help="Check EVVE runtime environment.")
    doctor_parser.add_argument("--json", action="store_true", help="Output deterministic JSON.")

    # convergence
    conv_parser = subparsers.add_parser("convergence", help="Iterative residual convergence tools.")
    conv_sub = conv_parser.add_subparsers(dest="conv_command", required=True)
    conv_analyze = conv_sub.add_parser("analyze", help="Analyze solver residual history JSON.")
    conv_analyze.add_argument("residuals_path", type=Path, help="Path to residual history JSON.")
    conv_analyze.add_argument("--json", action="store_true", help="Output deterministic JSON.")

    # grid
    grid_parser = subparsers.add_parser("grid", help="Grid convergence and GCI verification tools.")
    grid_sub = grid_parser.add_subparsers(dest="grid_command", required=True)
    grid_analyze = grid_sub.add_parser("analyze", help="Analyze mesh refinement study JSON.")
    grid_analyze.add_argument("study_path", type=Path, help="Path to refinement study JSON.")
    grid_analyze.add_argument("--json", action="store_true", help="Output deterministic JSON.")
    grid_refs = grid_sub.add_parser(
        "references", help="List supported grid-convergence and GCI methods."
    )
    grid_refs.add_argument("--json", action="store_true", help="Output deterministic JSON.")

    # conservation
    cons_parser = subparsers.add_parser(
        "conservation", help="Control-volume conservation auditing."
    )
    cons_sub = cons_parser.add_subparsers(dest="cons_command", required=True)
    cons_analyze = cons_sub.add_parser("analyze", help="Audit a conservation case JSON file.")
    cons_analyze.add_argument("case_path", type=Path, help="Path to conservation case JSON.")
    cons_analyze.add_argument("--json", action="store_true", help="Output deterministic JSON.")
    cons_validate = cons_sub.add_parser(
        "validate", help="Run physical/geometric consistency checks on a conservation case."
    )
    cons_validate.add_argument("case_path", type=Path, help="Path to conservation case JSON.")
    cons_validate.add_argument("--json", action="store_true", help="Output deterministic JSON.")
    cons_examples = cons_sub.add_parser("examples", help="List supported conservation modes.")
    cons_examples.add_argument("--json", action="store_true", help="Output deterministic JSON.")

    # uncertainty
    unc_parser = subparsers.add_parser("uncertainty", help="Measurement uncertainty evaluation.")
    unc_sub = unc_parser.add_subparsers(dest="unc_command", required=True)
    unc_ta = unc_sub.add_parser(
        "type-a", help="Evaluate Type A uncertainty from repeated measurements."
    )
    unc_ta.add_argument("input_path", type=Path, help="Path to Type A JSON input.")
    unc_ta.add_argument("--json", action="store_true", help="Output deterministic JSON.")
    unc_bg = unc_sub.add_parser("budget", help="Combine uncertainty components into a budget.")
    unc_bg.add_argument("input_path", type=Path, help="Path to uncertainty budget JSON input.")
    unc_bg.add_argument("--json", action="store_true", help="Output deterministic JSON.")
    unc_pr = unc_sub.add_parser(
        "propagate", help="Propagate uncertainties through a trusted model."
    )
    unc_pr.add_argument("input_path", type=Path, help="Path to propagation JSON input.")
    unc_pr.add_argument("--json", action="store_true", help="Output deterministic JSON.")
    unc_mc = unc_sub.add_parser("monte-carlo", help="Run deterministic Monte Carlo UQ.")
    unc_mc.add_argument("input_path", type=Path, help="Path to Monte Carlo JSON input.")
    unc_mc.add_argument("--json", action="store_true", help="Output deterministic JSON.")
    unc_cm = unc_sub.add_parser(
        "compare-methods", help="Compare first-order Taylor vs Monte Carlo propagation."
    )
    unc_cm.add_argument("input_path", type=Path, help="Path to Monte Carlo JSON input.")
    unc_cm.add_argument("--json", action="store_true", help="Output deterministic JSON.")

    # timeseries
    ts_parser = subparsers.add_parser("timeseries", help="Correlated time-series uncertainty.")
    ts_sub = ts_parser.add_subparsers(dest="ts_command", required=True)
    ts_an = ts_sub.add_parser("analyze", help="Analyze stationary time-series uncertainty.")
    ts_an.add_argument("input_path", type=Path, help="Path to time-series JSON input.")
    ts_an.add_argument("--json", action="store_true", help="Output deterministic JSON.")

    # validation
    val_parser = subparsers.add_parser("validation", help="Model-to-experiment validation tools.")
    val_sub = val_parser.add_subparsers(dest="val_command", required=True)
    val_cmp = val_sub.add_parser("compare", help="Compare simulation predictions to observations.")
    val_cmp.add_argument("case_path", type=Path, help="Path to validation case JSON.")
    val_cmp.add_argument("--json", action="store_true", help="Output deterministic JSON.")
    val_ex = val_sub.add_parser("examples", help="List supported validation and UQ capabilities.")
    val_ex.add_argument("--json", action="store_true", help="Output deterministic JSON.")

    return parser


def _cmd_references_list(as_json: bool) -> int:
    metas = DEFAULT_REGISTRY.list_metadata()
    if as_json:
        payload = [
            {
                "reference_id": m.reference_id,
                "model_id": m.model_id,
                "expression": m.expression,
                "parameters": list(m.parameters),
            }
            for m in metas
        ]
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for m in metas:
            print(f"{m.reference_id:<22} {m.expression:<32} params={','.join(m.parameters)}")
    return EXIT_SUCCESS


def _cmd_references_inspect(reference_id: str, as_json: bool) -> int:
    meta = DEFAULT_REGISTRY.inspect(reference_id)
    if as_json:
        payload = {
            "reference_id": meta.reference_id,
            "model_id": meta.model_id,
            "expression": meta.expression,
            "parameters": list(meta.parameters),
            "assumptions": list(meta.assumptions),
            "domain_description": meta.domain_description,
            "output_semantics": meta.output_semantics,
            "unit_policy": meta.unit_policy,
            "provenance": meta.provenance,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"Reference ID:  {meta.reference_id}")
        print(f"Model ID:      {meta.model_id}")
        print(f"Expression:    {meta.expression}")
        print(f"Parameters:    {', '.join(meta.parameters)}")
        print(f"Domain:        {meta.domain_description}")
        print(f"Output:        {meta.output_semantics}")
        print(f"Unit Policy:   {meta.unit_policy}")
        print(f"Provenance:    {meta.provenance}")
        print("Assumptions:")
        for assumption in meta.assumptions:
            print(f"  - {assumption}")
    return EXIT_SUCCESS


def _cmd_verify(
    case_path: Path,
    *,
    as_json: bool,
    evidence_dir: Path | None,
    output_path: Path | None,
) -> int:
    case = load_verification_case(case_path)
    store = EvidenceStore(evidence_dir) if evidence_dir is not None else None
    result, evidence = verify_case(case, evidence_store=store)

    rendered = (
        format_json_report(result, evidence=evidence) if as_json else format_text_report(result)
    )
    if output_path is not None:
        atomic_write_text(output_path, rendered + "\n", overwrite=True)

    print(rendered)
    return _CLASSIFICATION_EXIT_CODES[result.classification]


def _cmd_evidence_verify(evidence_path: Path, *, as_json: bool) -> int:
    store = EvidenceStore(evidence_path.parent)
    record = store.verify_file(evidence_path, enforce_base_dir=False)
    if as_json:
        payload = {
            "status": "VALID",
            "case_id": record.case_id,
            "classification": record.classification,
            "canonical_digest": record.canonical_digest,
            "schema_version": record.schema_version,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print("Evidence Status:   VALID")
        print(f"Case ID:           {record.case_id}")
        print(f"Classification:    {record.classification}")
        print(f"Canonical Digest:  {record.canonical_digest}")
    return EXIT_SUCCESS


def _cmd_schema_show() -> int:
    print(json.dumps(get_case_json_schema(), indent=2, sort_keys=True))
    return EXIT_SUCCESS


def _cmd_doctor(as_json: bool) -> int:
    info = {
        "evve_version": EVVE_VERSION,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "registered_references": list(DEFAULT_REGISTRY.list_ids()),
        "supported_unit_count": len(SUPPORTED_UNITS),
        "status": "OK",
    }
    if as_json:
        print(json.dumps(info, indent=2, sort_keys=True))
    else:
        print(f"EVVE Version:          {info['evve_version']}")
        print(f"Python Version:        {info['python_version']}")
        print(f"Platform:              {info['platform']}")
        print(f"Registered References: {', '.join(DEFAULT_REGISTRY.list_ids())}")
        print(f"Supported Units:       {info['supported_unit_count']}")
        print("Status:                OK")
    return EXIT_SUCCESS


def _cmd_convergence_analyze(residuals_path: Path, *, as_json: bool) -> int:
    history, policy = load_convergence_input(residuals_path)
    result = analyze_residual_history(history, policy)
    print(format_convergence_json(result) if as_json else format_convergence_text(result))
    return _CLASSIFICATION_EXIT_CODES[result.verification_classification]


def _cmd_grid_analyze(study_path: Path, *, as_json: bool) -> int:
    study = load_refinement_study(study_path)
    report = verify_refinement_study(study)
    print(format_grid_json(report) if as_json else format_grid_text(report))
    return _CLASSIFICATION_EXIT_CODES[report.classification]


def _cmd_grid_references(*, as_json: bool) -> int:
    methods = [
        {
            "method_id": "constant_ratio_observed_order",
            "formula": "p = ln((f3 - f2) / (f2 - f1)) / ln(r)",
            "requirements": "3+ refinement levels, constant r > 1, monotonic convergence",
        },
        {
            "method_id": "richardson_extrapolation",
            "formula": "f_ext = f1 + (f1 - f2) / (r^p - 1)",
            "requirements": "r > 1, finite p > 0, non-singular denominator",
        },
        {
            "method_id": "grid_convergence_index",
            "formula": "GCI_12 = Fs * |(f1 - f2) / f1| / (r^p - 1)",
            "requirements": (
                "Fs >= 1 (default 1.25 for 3-grid observed order), f1 != 0 for relative"
            ),
        },
    ]
    if as_json:
        print(json.dumps(methods, indent=2, sort_keys=True))
    else:
        for m in methods:
            print(f"{m['method_id']:<32} {m['formula']}")
    return EXIT_SUCCESS


def _cmd_conservation_analyze(case_path: Path, *, as_json: bool) -> int:
    case = load_conservation_case(case_path)
    result = audit_conservation(case)
    print(format_conservation_json(result) if as_json else format_conservation_text(result))
    return _CLASSIFICATION_EXIT_CODES[result.classification]


def _cmd_conservation_validate(case_path: Path, *, as_json: bool) -> int:
    case = load_conservation_case(case_path)
    res = check_physical_consistency(case)
    if as_json:
        print(json.dumps(res.to_dict(), indent=2, sort_keys=True))
    else:
        print(f"Consistent: {res.consistent}")
        print(f"Checks:     {', '.join(res.checks_passed)}")
        if res.issues:
            print(f"Issues:     {'; '.join(res.issues)}")
    return EXIT_SUCCESS if res.consistent else EXIT_INVALID_INPUT


def _cmd_conservation_examples(*, as_json: bool) -> int:
    modes = [
        {"mode": "steady_mass_balance", "equation": "sum(outward_flux) - sum(source) = 0"},
        {
            "mode": "transient_mass_balance",
            "equation": "dM/dt + sum(outward_flux) - sum(source) = 0",
        },
        {"mode": "energy_balance", "equation": "dE/dt + sum(outward_flux) - sum(source) = 0"},
        {"mode": "vector_flux_density", "equation": "Phi = (F . n) * A"},
        {"mode": "volumetric_source_density", "equation": "S = s * V"},
    ]
    if as_json:
        print(json.dumps(modes, indent=2, sort_keys=True))
    else:
        for m in modes:
            print(f"{m['mode']:<28} {m['equation']}")
    return EXIT_SUCCESS


def _cmd_uncertainty_type_a(input_path: Path, *, as_json: bool) -> int:
    obs, unit, autocorr = load_type_a_input(input_path)
    res = evaluate_type_a_uncertainty(obs, unit=unit, autocorrelated=autocorr)
    print(
        json.dumps(res.to_dict(), indent=2, sort_keys=True) if as_json else format_type_a_text(res)
    )
    return EXIT_SUCCESS


def _cmd_uncertainty_budget(input_path: Path, *, as_json: bool) -> int:
    params = load_budget_input(input_path)
    budget = combine_uncertainties(**params)
    print(
        json.dumps(budget.to_dict(), indent=2, sort_keys=True)
        if as_json
        else format_budget_text(budget)
    )
    return EXIT_SUCCESS


def _cmd_uncertainty_propagate(input_path: Path, *, as_json: bool) -> int:
    params = load_propagation_input(input_path)
    res = propagate_uncertainty(**params)
    print(
        json.dumps(res.to_dict(), indent=2, sort_keys=True)
        if as_json
        else format_propagation_text(res)
    )
    return EXIT_SUCCESS


def _cmd_validation_compare(case_path: Path, *, as_json: bool) -> int:
    case = load_validation_case(case_path)
    result = validate_experimental_case(case)
    print(format_validation_json(result) if as_json else format_validation_text(result))
    return _CLASSIFICATION_EXIT_CODES[result.classification]


def _cmd_validation_examples(*, as_json: bool) -> int:
    caps = [
        {"capability": "type_a_uncertainty", "formula": "u_A = s / sqrt(n)"},
        {
            "capability": "type_b_uncertainty",
            "formula": "Normal (sigma), Uniform (a/sqrt(3)), Triangular (a/sqrt(6))",
        },
        {"capability": "first_order_propagation", "formula": "u_y^2 = J * Sigma * J^T"},
        {
            "capability": "model_to_experiment",
            "formula": "d = prediction - observation; z = d / u_d",
        },
    ]
    if as_json:
        print(json.dumps(caps, indent=2, sort_keys=True))
    else:
        for c in caps:
            print(f"{c['capability']:<28} {c['formula']}")
    return EXIT_SUCCESS


def _cmd_uncertainty_monte_carlo(input_path: Path, *, as_json: bool) -> int:
    params = load_monte_carlo_input(input_path)
    res = run_monte_carlo(**params)
    print(format_monte_carlo_json(res) if as_json else format_monte_carlo_text(res))
    return _CLASSIFICATION_EXIT_CODES[res.classification]


def _cmd_uncertainty_compare_methods(input_path: Path, *, as_json: bool) -> int:
    params = load_monte_carlo_input(input_path)
    res = compare_uncertainty_methods(**params)
    if as_json:
        print(json.dumps(method_comparison_to_dict(res), indent=2, sort_keys=True))
    else:
        rel_str = f"{res.relative_std_diff:.2%}" if res.relative_std_diff is not None else "N/A"
        se_str = f"{res.mc_se:.4g}" if res.mc_se is not None else "N/A"
        print(f"Model:             {res.model_id}")
        print(f"First-Order Unc.:  {res.first_order_uncertainty:.6g} {res.output_unit}")
        print(f"Monte Carlo Std:   {res.mc_std:.6g} {res.output_unit} (SE={se_str})")
        print(f"Relative Std Diff: {rel_str}")
        print(f"Classification:    {res.classification.value}")
    return _CLASSIFICATION_EXIT_CODES[res.classification]


def _cmd_timeseries_analyze(input_path: Path, *, as_json: bool) -> int:
    obs, pol = load_time_series_input(input_path)
    res = analyze_time_series_uncertainty(obs, pol)
    print(format_time_series_json(res) if as_json else format_time_series_text(res))
    return _CLASSIFICATION_EXIT_CODES[res.classification]


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning stable process exit codes."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else EXIT_INVALID_INPUT
        return EXIT_SUCCESS if code == 0 else EXIT_INVALID_INPUT

    as_json = bool(getattr(args, "json", False))

    try:
        if args.command == "references":
            if args.ref_command == "list":
                return _cmd_references_list(as_json)
            if args.ref_command == "inspect":
                return _cmd_references_inspect(args.reference_id, as_json)
        elif args.command == "verify":
            return _cmd_verify(
                args.case_path,
                as_json=as_json,
                evidence_dir=args.evidence_dir,
                output_path=args.output,
            )
        elif args.command == "evidence" and args.ev_command == "verify":
            return _cmd_evidence_verify(args.evidence_path, as_json=as_json)
        elif args.command == "schema" and args.schema_command == "show":
            return _cmd_schema_show()
        elif args.command == "doctor":
            return _cmd_doctor(as_json)
        elif args.command == "convergence" and args.conv_command == "analyze":
            return _cmd_convergence_analyze(args.residuals_path, as_json=as_json)
        elif args.command == "grid":
            if args.grid_command == "analyze":
                return _cmd_grid_analyze(args.study_path, as_json=as_json)
            if args.grid_command == "references":
                return _cmd_grid_references(as_json=as_json)
        elif args.command == "conservation":
            if args.cons_command == "analyze":
                return _cmd_conservation_analyze(args.case_path, as_json=as_json)
            if args.cons_command == "validate":
                return _cmd_conservation_validate(args.case_path, as_json=as_json)
            if args.cons_command == "examples":
                return _cmd_conservation_examples(as_json=as_json)
        elif args.command == "uncertainty":
            if args.unc_command == "type-a":
                return _cmd_uncertainty_type_a(args.input_path, as_json=as_json)
            if args.unc_command == "budget":
                return _cmd_uncertainty_budget(args.input_path, as_json=as_json)
            if args.unc_command == "propagate":
                return _cmd_uncertainty_propagate(args.input_path, as_json=as_json)
            if args.unc_command == "monte-carlo":
                return _cmd_uncertainty_monte_carlo(args.input_path, as_json=as_json)
            if args.unc_command == "compare-methods":
                return _cmd_uncertainty_compare_methods(args.input_path, as_json=as_json)
        elif args.command == "timeseries" and args.ts_command == "analyze":
            return _cmd_timeseries_analyze(args.input_path, as_json=as_json)
        elif args.command == "validation":
            if args.val_command == "compare":
                return _cmd_validation_compare(args.case_path, as_json=as_json)
            if args.val_command == "examples":
                return _cmd_validation_examples(as_json=as_json)
        return EXIT_INVALID_INPUT
    except UnsupportedVerificationError as exc:
        _emit_error(exc, as_json=as_json)
        return EXIT_UNSUPPORTED
    except EVVEError as exc:
        _emit_error(exc, as_json=as_json)
        return EXIT_INVALID_INPUT
    except OSError as exc:
        if as_json:
            print(json.dumps({"error": {"code": "EVVE_OPERATIONAL_ERROR", "message": str(exc)}}))
        else:
            print(f"Operational error: {exc}", file=sys.stderr)
        return EXIT_OPERATIONAL_ERROR


def _emit_error(exc: EVVEError, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps({"error": exc.to_dict()}, indent=2, sort_keys=True))
    else:
        print(f"Error [{exc.code}]: {exc.message}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
