# Engineering Verification & Validation Engine (EVVE)

Researchers checking computational results can start with this **experimental preview**. Evaluate analytical references, convergence, uncertainty and scientific acceptance criteria with traceable evidence.

[Release notes](RELEASE_NOTES.md) · [Wider ecosystem and tested integrations](ECOSYSTEM.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Apache-2.0 license](LICENSE)

## First run and checks

From a clean checkout with Python 3.14 in an activated virtual environment, run the following commands. Use a fresh working directory for examples that write results.

~~~shell
python -m pip install -e ".[dev]"
evve verify examples/analytical_verification.json
python -m pytest -q
~~~

Check reference provenance before relying on a decision. Synthetic observations demonstrate the method without validating hardware.

**Version:** `0.6.0` (Phase 6 — LHS, Halton QMC, Randomized QMC, Gaussian-Copula Sampling & ESS Hardening)
Owner-controlled source is licensed under the [Apache License 2.0](LICENSE) (SPDX-License-Identifier: Apache-2.0). Third-party materials retain their own terms.

---

## Purpose

EVVE is an independent, deterministic scientific verification and validation framework. Phase 1 establishes the typed data contracts, conservative unit policy, pointwise numerical comparison core, deterministic analytical reference registry, tamper-evident SHA-256 evidence records, strict JSON input validation, and CLI.

> **Important Scope Notice:** Phase 1 is a foundational verification core, **not** a complete CFD/FEA verification or physical validation suite. It supports direct pointwise analytical comparisons, reference dataset comparisons, and regression checks only.

## Verification vs. Validation

EVVE enforces strict scientific boundaries between four distinct activities:

- **Code verification:** Assessing whether implemented numerical algorithms solve the intended mathematical equations correctly.
- **Solution verification:** Estimating numerical error in a computed solution.
- **Validation:** Assessing how accurately a mathematical/computational model represents physical reality for an intended application using suitable experimental evidence.
- **Software regression testing:** Detecting unintended changes in software behavior.

A passing analytical comparison or regression check does **not** validate a physical model, and execution evidence does **not** establish physical accuracy or certification.

## Installation

Install from source in a clean Python 3.11+ environment:

```bash
pip install .
```

For development and testing:

```bash
pip install -e ".[dev]"
```

## Quick Start

```bash
evve --version
evve references list
evve references inspect harmonic_oscillator
evve verify examples/analytical_verification.json
evve verify examples/failing_verification.json --json
evve convergence analyze examples/residuals_convergent.json
evve grid analyze examples/grid_second_order.json
evve grid references
evve conservation analyze examples/conservation_steady_mass.json
evve conservation validate examples/conservation_energy_vector_flux.json
evve conservation examples
evve uncertainty type-a examples/uncertainty_type_a.json
evve uncertainty budget examples/uncertainty_budget.json
evve uncertainty propagate examples/uncertainty_propagate_product.json
evve uncertainty monte-carlo examples/mc_product_normal.json
evve uncertainty monte-carlo examples/mc_rqmc_copula.json
evve uncertainty compare-methods examples/mc_lhs_product.json
evve grid analyze examples/grid_unequal_ratio_valid.json
evve timeseries analyze examples/timeseries_negative_acf_bartlett.json
evve validation compare examples/validation_agreement.json
evve validation examples
```

## Supported Analytical References (Phase 1)

| Reference ID | Expression | Parameters | Domain / Notes |
| --- | --- | --- | --- |
| `constant` | `f(x) = C` | `C` | Finite real `x` |
| `linear` | `f(x) = a*x + b` | `a, b` | Finite real `x` |
| `quadratic` | `f(x) = a*x^2 + b*x + c` | `a, b, c` | Finite real `x` (Horner evaluation) |
| `exponential_decay` | `f(t) = A*exp(-k*t)` | `A, k` | `k >= 0`, `t >= 0` |
| `harmonic_oscillator` | `x(t) = A*cos(omega*t + phi)` | `A, omega, phi` | Idealized undamped reference (`omega >= 0`), not a general damped solution |

## SDK Example

```python
from pathlib import Path
from evve import load_verification_case, verify_case

case = load_verification_case(Path("examples/analytical_verification.json"))
result, evidence = verify_case(case)
print(result.classification.value, result.metrics.rmse, evidence.canonical_digest)
```

## Evidence Model

Every verification run produces a typed `EvidenceRecord` with:
- Canonical JSON serialization (`sort_keys=True`, NFC Unicode, `-0.0` normalized to `0.0`, no `NaN`/`Infinity`).
- SHA-256 `canonical_digest` computed over the deterministic scientific payload (excluding volatile timestamps/environment metadata).
- Explicit note stating that evidence proves execution integrity only, not physical validity or cryptographic authorship.

## Documentation

- [Architecture](docs/architecture.md)
- [Scientific Methodology](docs/scientific-methodology.md)
- [Data Contracts](docs/data-contracts.md)
- [CLI Reference](docs/cli-reference.md)
- [SDK Reference](docs/sdk-reference.md)
- [Limitations](docs/limitations.md)
- [Numerical Convergence](docs/numerical-convergence.md)
- [Residual Diagnostics](docs/residual-diagnostics.md)
- [Grid Convergence](docs/grid-convergence.md)
- [Richardson Extrapolation](docs/richardson-extrapolation.md)
- [GCI Methodology](docs/gci-methodology.md)
- [Evidence Schema](docs/evidence-schema.md)
- [Scientific Limitations](docs/scientific-limitations.md)
- [v0.2.0 Scientific Audit](docs/audits/v0.2.0-scientific-audit.md)
- [Conservation Theory](docs/conservation-theory.md)
- [Control-Volume Balances](docs/control-volume-balances.md)
- [Boundary Flux Conventions](docs/boundary-flux-conventions.md)
- [Physical Consistency](docs/physical-consistency.md)
- [Conservation Evidence](docs/conservation-evidence.md)
- [v0.3.0 Scientific & Test Audit](docs/audits/v0.3.0-scientific-and-test-audit.md)
- [Experimental Validation](docs/experimental-validation.md)
- [Measurement Uncertainty](docs/measurement-uncertainty.md)
- [Type A & Type B Uncertainty](docs/type-a-type-b-uncertainty.md)
- [Uncertainty Propagation](docs/uncertainty-propagation.md)
- [Covariance & Correlation](docs/covariance-and-correlation.md)
- [Uncertainty Budgets](docs/uncertainty-budgets.md)
- [Validation Metrics](docs/validation-metrics.md)
- [Validation Evidence](docs/validation-evidence.md)
- [v0.4.0 Scientific Reliability Audit](docs/audits/v0.4.0-scientific-reliability-audit.md)
- [Monte Carlo Uncertainty](docs/monte-carlo-uncertainty.md)
- [Nonlinear Uncertainty](docs/nonlinear-uncertainty.md)
- [Monte Carlo Convergence](docs/monte-carlo-convergence.md)
- [Correlated Sampling](docs/correlated-sampling.md)
- [Unequal-Ratio Grid Convergence](docs/unequal-ratio-grid-convergence.md)
- [Time-Series Uncertainty](docs/time-series-uncertainty.md)
- [Autocorrelation & Effective Sample Size](docs/autocorrelation-and-effective-sample-size.md)
- [Scientific Reliability](docs/scientific-reliability.md)
- [v0.5.0 Scientific Audit](docs/audits/v0.5.0-scientific-audit.md)
- [QMC & RQMC Sampling](docs/qmc-and-rqmc.md)
- [Gaussian-Copula Sampling](docs/gaussian-copula.md)

## Public preview

Experimental local release. Release checks used Windows with Python 3.14. Other platforms depend on the tested configurations for each component. Example observations are synthetic. Acceptance depends on supplied references and uncertainty.

After installing development dependencies, run `python -m pytest` from the repository root. See [license](LICENSE), [contributing](CONTRIBUTING.md) and [security reporting](SECURITY.md).
