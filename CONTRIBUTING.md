# Contributing to EVVE

Submit only contributions you are authorized to provide under Apache-2.0.

## Guidelines

1. Preserve the strict distinction between code verification, solution verification, physical validation, and regression testing.
2. Never introduce silent unit conversions, silent interpolation, silent sorting, or `NaN`/`Infinity` handling that masks invalid inputs.
3. Keep the core package dependency-free (Python 3.11+ standard library) unless an optional dependency is explicitly justified.
4. All changes must include deterministic unit tests with independently calculated expected values.
5. Run `pytest`, `ruff check .`, and `mypy --strict src/evve` before submitting changes.
