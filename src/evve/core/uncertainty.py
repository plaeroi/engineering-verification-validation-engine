"""Measurement uncertainty (Type A, Type B), covariance validation, and first-order propagation."""

from __future__ import annotations

import math
from collections.abc import Sequence

from evve.contracts._validators import validate_finite_float
from evve.contracts.convergence import NumericalAssumption, VerificationWarning
from evve.contracts.validation import (
    MAX_REPETITIONS,
    CovarianceMatrix,
    DistributionType,
    MeasurementModelId,
    TypeAUncertaintyResult,
    TypeBUncertaintyResult,
    UncertaintyBudget,
    UncertaintyBudgetEntry,
    UncertaintyComponent,
    UncertaintyPropagationResult,
)
from evve.core.validation import convert_scalar, validate_unit_compatibility
from evve.exceptions import (
    ContractError,
    ResourceLimitError,
    ToleranceError,
    UnsupportedVerificationError,
)


def evaluate_type_a_uncertainty(
    observations: Sequence[float],
    *,
    unit: str = "1",
    autocorrelated: bool = False,
) -> TypeAUncertaintyResult:
    """Evaluate Type A standard uncertainty of the mean for independent repeated observations."""
    if autocorrelated:
        raise UnsupportedVerificationError(
            "Autocorrelated time-series Type A uncertainty is not supported in EVVE Phase 4."
        )
    if isinstance(observations, (str, bytes)):
        raise ContractError("observations must be a sequence of finite real numbers.")
    n = len(observations)
    if n < 2:
        raise ContractError(f"Type A uncertainty requires at least 2 observations, got {n}.")
    if n > MAX_REPETITIONS:
        raise ResourceLimitError(
            f"Observation count ({n}) exceeds maximum repetitions ({MAX_REPETITIONS})."
        )
    vals = [validate_finite_float(x, f"observations[{i}]") for i, x in enumerate(observations)]
    mean = math.fsum(vals) / n
    ss = math.fsum((x - mean) ** 2 for x in vals)
    sample_std = math.sqrt(ss / (n - 1))
    u_mean = sample_std / math.sqrt(n)

    assumptions = (
        NumericalAssumption(
            assumption_id="type_a_independence",
            statement=(
                "Assumes repeated observations are mutually "
                "independent and identically distributed."
            ),
        ),
    )
    return TypeAUncertaintyResult(
        sample_count=n,
        mean=mean,
        sample_std=sample_std,
        standard_uncertainty_mean=u_mean,
        unit=unit,
        degrees_of_freedom=n - 1,
        assumptions=assumptions,
    )


def evaluate_type_b_uncertainty(
    distribution: DistributionType | str,
    parameter: float,
    *,
    unit: str = "1",
) -> TypeBUncertaintyResult:
    """Evaluate Type B standard uncertainty from a declared distribution model."""
    try:
        dist = (
            distribution
            if isinstance(distribution, DistributionType)
            else DistributionType(distribution)
        )
    except ValueError as exc:
        raise UnsupportedVerificationError(
            f"Unsupported Type B distribution: {distribution!r}."
        ) from exc

    param = validate_finite_float(parameter, "parameter")
    if param < 0.0:
        raise ContractError(f"Type B distribution parameter must be >= 0.0, got {param}.")

    if dist == DistributionType.NORMAL:
        u = param
        stmt = "Normal distribution: standard uncertainty equals supplied standard deviation sigma."
    elif dist == DistributionType.UNIFORM:
        u = param / math.sqrt(3.0)
        stmt = "Symmetric uniform distribution over [-a, +a]: u = a / sqrt(3)."
    elif dist == DistributionType.TRIANGULAR:
        u = param / math.sqrt(6.0)
        stmt = "Symmetric triangular distribution over [-a, +a]: u = a / sqrt(6)."
    else:
        raise UnsupportedVerificationError(
            f"Distribution {dist.value!r} is not supported for Type B evaluation."
        )

    return TypeBUncertaintyResult(
        distribution=dist,
        parameter=param,
        standard_uncertainty=u,
        unit=unit,
        assumptions=(NumericalAssumption(assumption_id="type_b_distribution", statement=stmt),),
    )


def validate_covariance_matrix(cov: CovarianceMatrix) -> None:
    """Validate symmetry, non-negative variances, Cauchy-Schwarz bounds, and PSD."""
    n = len(cov.variable_names)
    m = [list(row) for row in cov.matrix]
    tol = cov.psd_tol

    for i in range(n):
        if m[i][i] < 0.0:
            raise ContractError(f"Covariance matrix diagonal [{i}][{i}] is negative ({m[i][i]}).")
        for j in range(i + 1, n):
            scale_sym = max(abs(m[i][j]), abs(m[j][i]), 1.0)
            if abs(m[i][j] - m[j][i]) > tol * scale_sym:
                raise ContractError(
                    f"Covariance matrix is not symmetric at ({i}, {j}): {m[i][j]} vs {m[j][i]}."
                )
            bound = math.sqrt(m[i][i] * m[j][j])
            if abs(m[i][j]) > bound * (1.0 + tol) + tol:
                raise ContractError(
                    f"Covariance entry ({i}, {j}) = {m[i][j]} violates Cauchy-Schwarz "
                    f"correlation bound |cov| <= sqrt(var_i * var_j) = {bound}."
                )

    # Pivoted LDL^T check for positive semidefiniteness
    work = [[m[i][j] for j in range(n)] for i in range(n)]
    scale_all = max((abs(m[i][i]) for i in range(n)), default=1.0)
    scale_all = max(scale_all, 1.0)
    for k in range(n):
        piv = max(range(k, n), key=lambda idx: work[idx][idx])
        if work[piv][piv] < -tol * scale_all:
            raise ContractError(
                f"Covariance matrix is indefinite (negative pivot {work[piv][piv]})."
            )
        if piv != k:
            work[k], work[piv] = work[piv], work[k]
            for row in work:
                row[k], row[piv] = row[piv], row[k]
        d_k = work[k][k]
        if d_k <= tol * scale_all:
            for j in range(k + 1, n):
                if abs(work[j][k]) > tol * scale_all:
                    raise ContractError(
                        "Covariance matrix is indefinite (nonzero off-diagonal on zero pivot)."
                    )
            continue
        for i in range(k + 1, n):
            factor = work[i][k] / d_k
            for j in range(i, n):
                work[i][j] -= factor * work[j][k]
                work[j][i] = work[i][j]


def combine_uncertainties(
    quantity_name: str,
    components: Sequence[UncertaintyComponent],
    *,
    target_unit: str | None = None,
    allow_unit_conversion: bool = False,
    covariance: CovarianceMatrix | None = None,
    coverage_factor: float | None = None,
) -> UncertaintyBudget:
    """Combine uncertainty components into an UncertaintyBudget."""
    if len(components) == 0:
        raise ContractError("At least one UncertaintyComponent is required.")

    seen_ids: set[str] = set()
    for comp in components:
        if comp.component_id in seen_ids:
            raise ContractError(f"Duplicate uncertainty component_id: {comp.component_id!r}.")
        seen_ids.add(comp.component_id)

    if any(comp.correlated for comp in components) and covariance is None:
        raise UnsupportedVerificationError(
            "Correlated uncertainty components require an explicit CovarianceMatrix; "
            "EVVE does not assume independence when correlation is declared."
        )

    unit = target_unit or components[0].unit
    entries: list[UncertaintyBudgetEntry] = []
    aligned_u: list[float] = []
    sens_list: list[float] = []

    for comp in components:
        needs_conv = validate_unit_compatibility(
            comp.unit, unit, allow_conversion=allow_unit_conversion, role=comp.component_id
        )
        u_val = (
            convert_scalar(comp.standard_uncertainty, comp.unit, unit)
            if needs_conv
            else comp.standard_uncertainty
        )
        aligned_u.append(u_val)
        sens_list.append(comp.sensitivity)
        var_contrib = (comp.sensitivity * u_val) ** 2
        entries.append(
            UncertaintyBudgetEntry(
                component_id=comp.component_id,
                evaluation_type=comp.evaluation_type.value,
                distribution=comp.distribution.value,
                standard_uncertainty=u_val,
                unit=unit,
                sensitivity=comp.sensitivity,
                variance_contribution=var_contrib,
                correlation_assumption="correlated_via_covariance" if covariance else "independent",
                degrees_of_freedom=comp.degrees_of_freedom,
                provenance=comp.provenance,
            )
        )

    if covariance is None:
        total_var = math.fsum(e.variance_contribution for e in entries)
    else:
        validate_covariance_matrix(covariance)
        comp_ids = [c.component_id for c in components]
        if set(covariance.variable_names) != set(comp_ids):
            raise ContractError(
                f"CovarianceMatrix variable_names ({list(covariance.variable_names)}) must match "
                f"component_ids ({comp_ids})."
            )
        idx_map = {name: idx for idx, name in enumerate(covariance.variable_names)}
        total_var = math.fsum(
            sens_list[i]
            * sens_list[j]
            * covariance.matrix[idx_map[comp_ids[i]]][idx_map[comp_ids[j]]]
            for i in range(len(components))
            for j in range(len(components))
        )
        if total_var < -1e-12 * max(abs(total_var), 1.0):
            raise ContractError(f"Propagated variance is negative ({total_var}).")
        total_var = max(0.0, total_var)

    u_c = math.sqrt(total_var)
    expanded: float | None = None
    if coverage_factor is not None:
        k = validate_finite_float(coverage_factor, "coverage_factor")
        if k <= 0.0:
            raise ToleranceError("coverage_factor must be > 0.0.")
        expanded = k * u_c

    assumptions = (
        NumericalAssumption(
            assumption_id="uncertainty_combination",
            statement=(
                "Combined via J*Sigma*J^T using supplied CovarianceMatrix."
                if covariance is not None
                else "Combined in quadrature assuming mutually independent components."
            ),
        ),
    )

    return UncertaintyBudget(
        quantity_name=quantity_name,
        unit=unit,
        entries=tuple(entries),
        combined_standard_uncertainty=u_c,
        coverage_factor=coverage_factor,
        expanded_uncertainty=expanded,
        correlated=(covariance is not None),
        assumptions=assumptions,
    )


def propagate_uncertainty(
    model_id: MeasurementModelId | str,
    values: Sequence[float],
    uncertainties: Sequence[float] | None = None,
    *,
    covariance: CovarianceMatrix | None = None,
    sensitivities: Sequence[float] | None = None,
    weights: Sequence[float] | None = None,
    input_units: Sequence[str] | None = None,
    output_unit: str = "1",
    coverage_factor: float | None = None,
) -> UncertaintyPropagationResult:
    """First-order uncertainty propagation ``u_y^2 = J * Sigma * J^T`` for trusted models."""
    try:
        model = (
            model_id if isinstance(model_id, MeasurementModelId) else MeasurementModelId(model_id)
        )
    except ValueError as exc:
        raise UnsupportedVerificationError(f"Unsupported measurement model: {model_id!r}.") from exc

    if len(values) == 0:
        raise ContractError("values must be non-empty.")
    xs = [validate_finite_float(v, f"values[{i}]") for i, v in enumerate(values)]
    n = len(xs)

    if covariance is None:
        if uncertainties is None or len(uncertainties) != n:
            raise ContractError(
                "uncertainties of matching length are required when covariance is not supplied."
            )
        us = [validate_finite_float(u, f"uncertainties[{i}]") for i, u in enumerate(uncertainties)]
        if any(u < 0.0 for u in us):
            raise ContractError("All input standard uncertainties must be >= 0.0.")
        sigma = [[(us[i] ** 2 if i == j else 0.0) for j in range(n)] for i in range(n)]
    else:
        validate_covariance_matrix(covariance)
        if len(covariance.variable_names) != n:
            raise ContractError(
                f"CovarianceMatrix dimension "
                f"({len(covariance.variable_names)}) must match values ({n})."
            )
        sigma = [list(row) for row in covariance.matrix]

    if model in (MeasurementModelId.SUM, MeasurementModelId.DIFFERENCE) and input_units is not None:
        if len(input_units) != n:
            raise ContractError("input_units length must match values.")
        for idx, u_str in enumerate(input_units):
            validate_unit_compatibility(
                u_str, output_unit, allow_conversion=False, role=f"input[{idx}]"
            )

    if model == MeasurementModelId.SUM:
        y_val = math.fsum(xs)
        jac = [1.0] * n
    elif model == MeasurementModelId.DIFFERENCE:
        if n != 2:
            raise ContractError(f"DIFFERENCE model requires exactly 2 inputs, got {n}.")
        y_val = xs[0] - xs[1]
        jac = [1.0, -1.0]
    elif model == MeasurementModelId.PRODUCT:
        if n < 2:
            raise ContractError("PRODUCT model requires at least 2 inputs.")
        y_val = math.prod(xs)
        jac = [math.prod(xs[j] for j in range(n) if j != i) for i in range(n)]
    elif model == MeasurementModelId.RATIO:
        if n != 2:
            raise ContractError(f"RATIO model requires exactly 2 inputs, got {n}.")
        denom_scale = max(abs(xs[0]), 1.0)
        if abs(xs[1]) <= 1e-15 * denom_scale:
            raise ContractError(f"RATIO denominator xs[1]={xs[1]} is zero or near-singular.")
        y_val = xs[0] / xs[1]
        jac = [1.0 / xs[1], -xs[0] / (xs[1] * xs[1])]
    elif model == MeasurementModelId.LINEAR_COMBINATION:
        if weights is None or len(weights) != n:
            raise ContractError("LINEAR_COMBINATION requires weights matching values length.")
        ws = [validate_finite_float(w, f"weights[{i}]") for i, w in enumerate(weights)]
        y_val = math.fsum(w * x for w, x in zip(ws, xs, strict=True))
        jac = ws
    else:
        # EXPLICIT_SENSITIVITIES
        if sensitivities is None or len(sensitivities) != n:
            raise ContractError(
                "EXPLICIT_SENSITIVITIES requires sensitivities matching values length."
            )
        jac = [validate_finite_float(s, f"sensitivities[{i}]") for i, s in enumerate(sensitivities)]
        y_val = math.fsum(s * x for s, x in zip(jac, xs, strict=True))

    if not math.isfinite(y_val):
        raise ContractError("Measurement model evaluation produced non-finite output.")

    var_y = math.fsum(jac[i] * jac[j] * sigma[i][j] for i in range(n) for j in range(n))
    warnings: list[VerificationWarning] = []
    if var_y < 0.0:
        if var_y >= -1e-12 * max(abs(y_val), 1.0):
            var_y = 0.0
            warnings.append(
                VerificationWarning(
                    code="EVVE_ROUNDOFF_VARIANCE_CLAMP",
                    message="Tiny negative roundoff variance clamped to 0.0.",
                )
            )
        else:
            raise ContractError(f"Propagated variance is materially negative: {var_y}.")

    u_y = math.sqrt(var_y)
    expanded: float | None = None
    if coverage_factor is not None:
        k = validate_finite_float(coverage_factor, "coverage_factor")
        if k <= 0.0:
            raise ToleranceError("coverage_factor must be > 0.0.")
        expanded = k * u_y

    assumptions = (
        NumericalAssumption(
            assumption_id="first_order_taylor",
            statement=(
                "Uses first-order local linear propagation u_y^2 ≈ J * Sigma * J^T; "
                "not exact for strongly nonlinear models."
            ),
        ),
    )

    return UncertaintyPropagationResult(
        model_id=model.value,
        output_value=y_val,
        combined_standard_uncertainty=u_y,
        combined_variance=var_y,
        output_unit=output_unit,
        sensitivities=tuple(jac),
        coverage_factor=coverage_factor,
        expanded_uncertainty=expanded,
        assumptions=assumptions,
        warnings=tuple(warnings),
    )
