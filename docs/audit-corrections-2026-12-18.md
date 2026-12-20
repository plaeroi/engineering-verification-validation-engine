# Numerical range and contract compatibility corrections

Finite datasets can still produce norms or relative errors beyond finite binary64 range. Metric computation now raises NumericalRangeError (EVVE_NUMERICAL_RANGE_ERROR), allowing verify_case to return ERROR plus valid evidence by default. raise_on_error=True raises the domain exception. No infinity or NaN is silently accepted into evidence. Aggregates that cannot be represented are explicitly rejected rather than clipping or fabricating a value.

Relative L2 uses scaled sums and mantissa/exponent arithmetic independently of the rounded norms. A reference norm outside binary64 range does not prevent a representable ratio, and subnormal norms do not create a spurious ratio of one. Regressions include identical and ten-percent-offset large arrays, plus an independently derived sqrt(3)/2 subnormal case. The unweighted discrete norm definition is unchanged.

Regressions cover overflowing L1, subtraction and relative error. Public enum string/format display and JSON values are preserved while modernizing enum definitions. Existing lint and typing failures were corrected without changing norm definitions or evidence schema versions.

Validation includes original-revision failing regressions, full tests, strict typing, lint, packaging, and real UESO/EWE/ICD/UEAB/EVVE workflows with both accepted and rejected numerical outcomes. Physical validation and unexecuted platform matrices remain separate qualification tasks.
