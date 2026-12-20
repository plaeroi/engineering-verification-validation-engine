"""Safe I/O and versioned JSON schema parsing for EVVE."""

from evve.io.conservation_io import (
    CONSERVATION_SCHEMA_VERSION,
    load_conservation_case,
    parse_conservation_case,
)
from evve.io.convergence_io import (
    CONVERGENCE_SCHEMA_VERSION,
    load_convergence_input,
    load_refinement_study,
    parse_convergence_input,
    parse_refinement_study,
)
from evve.io.json_io import (
    CASE_SCHEMA_VERSION,
    get_case_json_schema,
    load_verification_case,
    parse_verification_case,
)
from evve.io.phase5_io import (
    PHASE5_SCHEMA_VERSION,
    load_monte_carlo_input,
    load_time_series_input,
)
from evve.io.safety import (
    MAX_JSON_BYTES,
    MAX_JSON_DEPTH,
    atomic_write_text,
    safe_loads_json,
    safe_read_json_file,
    validate_safe_identifier,
    validate_safe_input_path,
)
from evve.io.validation_io import (
    VALIDATION_SCHEMA_VERSION,
    load_budget_input,
    load_propagation_input,
    load_type_a_input,
    load_validation_case,
    parse_validation_case,
)

__all__ = [
    "CASE_SCHEMA_VERSION",
    "CONSERVATION_SCHEMA_VERSION",
    "CONVERGENCE_SCHEMA_VERSION",
    "MAX_JSON_BYTES",
    "MAX_JSON_DEPTH",
    "PHASE5_SCHEMA_VERSION",
    "VALIDATION_SCHEMA_VERSION",
    "atomic_write_text",
    "get_case_json_schema",
    "load_budget_input",
    "load_conservation_case",
    "load_convergence_input",
    "load_monte_carlo_input",
    "load_propagation_input",
    "load_refinement_study",
    "load_time_series_input",
    "load_type_a_input",
    "load_validation_case",
    "load_verification_case",
    "parse_conservation_case",
    "parse_convergence_input",
    "parse_refinement_study",
    "parse_validation_case",
    "parse_verification_case",
    "safe_loads_json",
    "safe_read_json_file",
    "validate_safe_identifier",
    "validate_safe_input_path",
]
