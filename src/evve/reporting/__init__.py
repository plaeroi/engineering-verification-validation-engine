"""Reporting formatters for EVVE."""

from evve.reporting.conservation_report import (
    conservation_result_to_dict,
    format_conservation_json,
    format_conservation_text,
)
from evve.reporting.convergence_report import (
    convergence_result_to_dict,
    format_convergence_json,
    format_convergence_text,
    format_grid_json,
    format_grid_text,
    grid_report_to_dict,
)
from evve.reporting.json_report import format_json_report, result_to_dict
from evve.reporting.phase5_report import (
    format_monte_carlo_json,
    format_monte_carlo_text,
    format_time_series_json,
    format_time_series_text,
    method_comparison_to_dict,
    monte_carlo_result_to_dict,
    time_series_result_to_dict,
)
from evve.reporting.text_report import format_text_report
from evve.reporting.validation_report import (
    format_budget_text,
    format_propagation_text,
    format_type_a_text,
    format_validation_json,
    format_validation_text,
    validation_result_to_dict,
)

__all__ = [
    "conservation_result_to_dict",
    "convergence_result_to_dict",
    "format_budget_text",
    "format_conservation_json",
    "format_conservation_text",
    "format_convergence_json",
    "format_convergence_text",
    "format_grid_json",
    "format_grid_text",
    "format_json_report",
    "format_monte_carlo_json",
    "format_monte_carlo_text",
    "format_propagation_text",
    "format_text_report",
    "format_time_series_json",
    "format_time_series_text",
    "format_type_a_text",
    "format_validation_json",
    "format_validation_text",
    "grid_report_to_dict",
    "method_comparison_to_dict",
    "monte_carlo_result_to_dict",
    "result_to_dict",
    "time_series_result_to_dict",
    "validation_result_to_dict",
]
