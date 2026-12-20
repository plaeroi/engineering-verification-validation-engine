# Experimental Validation

EVVE v0.4.0 compares `SimulationPrediction` against `ExperimentalObservation` under strict alignment:
- Quantity names, sampling methods (`pointwise`, `spatial_average`, `time_average`, `integral`), coordinate frames, configurations, operating regimes, and `independent_vars` (within `condition_atol`) must align.
- Misaligned conditions or missing required uncertainties return `INCONCLUSIVE` rather than `PASS` or `FAIL`.
- `PASS` indicates agreement under declared conditions, tolerances, and uncertainty assumptions—not universal model validity.
