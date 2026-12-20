"""Core verification, alignment, metrics, and tolerance evaluation for EVVE."""

from evve.core.comparison import PointwiseComparisonOutcome, evaluate_tolerances
from evve.core.conservation import (
    audit_conservation,
    check_physical_consistency,
    integrate_boundary_flux,
    integrate_source_term,
    validate_control_volume,
)
from evve.core.convergence import analyze_residual_history
from evve.core.engine import EVVE_VERSION, verify_case
from evve.core.experimental_validation import (
    compare_prediction_to_experiment,
    validate_experimental_case,
)
from evve.core.grid import (
    calculate_gci,
    estimate_observed_order,
    estimate_unequal_ratio_order,
    richardson_extrapolate,
    verify_refinement_study,
)
from evve.core.metrics import compute_error_metrics
from evve.core.monte_carlo import (
    analyze_monte_carlo_convergence,
    compare_uncertainty_methods,
    run_monte_carlo,
)
from evve.core.time_series import (
    analyze_time_series_uncertainty,
    estimate_effective_sample_size,
)
from evve.core.uncertainty import (
    combine_uncertainties,
    evaluate_type_a_uncertainty,
    evaluate_type_b_uncertainty,
    propagate_uncertainty,
    validate_covariance_matrix,
)
from evve.core.validation import (
    SUPPORTED_UNITS,
    UnitSpec,
    convert_quantity,
    convert_scalar,
    get_unit_spec,
    validate_and_align_datasets,
    validate_frame_compatibility,
    validate_unit_compatibility,
)

__all__ = [
    "EVVE_VERSION",
    "SUPPORTED_UNITS",
    "PointwiseComparisonOutcome",
    "UnitSpec",
    "analyze_monte_carlo_convergence",
    "analyze_residual_history",
    "analyze_time_series_uncertainty",
    "audit_conservation",
    "calculate_gci",
    "check_physical_consistency",
    "combine_uncertainties",
    "compare_prediction_to_experiment",
    "compare_uncertainty_methods",
    "compute_error_metrics",
    "convert_quantity",
    "convert_scalar",
    "estimate_effective_sample_size",
    "estimate_observed_order",
    "estimate_unequal_ratio_order",
    "evaluate_tolerances",
    "evaluate_type_a_uncertainty",
    "evaluate_type_b_uncertainty",
    "get_unit_spec",
    "integrate_boundary_flux",
    "integrate_source_term",
    "propagate_uncertainty",
    "richardson_extrapolate",
    "run_monte_carlo",
    "validate_and_align_datasets",
    "validate_control_volume",
    "validate_covariance_matrix",
    "validate_experimental_case",
    "validate_frame_compatibility",
    "validate_unit_compatibility",
    "verify_case",
    "verify_refinement_study",
]
