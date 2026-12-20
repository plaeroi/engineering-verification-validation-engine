# Physical Consistency Checks

`evve.core.conservation.check_physical_consistency(case)` verifies:
- Dimensional compatibility of `ConservedQuantity.rate_unit` and `ControlVolume.volume_unit`.
- Uniqueness of `boundary_ids` and `source_ids` (no double counting).
- Absence of unexpected boundaries outside `ControlVolume.boundary_ids`.
- Complete boundary coverage (missing boundaries produce `INCONCLUSIVE` when `require_all_boundaries=True`, never `PASS` or `FAIL`).
- Transient storage presence when `steady_state=False`.

EVVE separates **algebraic closure** (balance terms sum to zero within tolerance) from **physical completeness** and **physical validation**.
