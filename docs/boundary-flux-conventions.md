# Boundary Flux Conventions

`BoundaryFlux` enforces mutually exclusive modes:

1. **`integrated`**: Pre-integrated signed outward flux `Phi` in rate units.
2. **`normal_density`**: Normal flux density `j_n` multiplied by positive face `area` (`Phi = j_n * A`).
3. **`vector_density`**: Vector flux density `F` dotted with unit outward normal `n` and multiplied by `area` (`Phi = (F · n) * A`).

All modes require `orientation_convention="outward_positive"`. In `vector_density` mode, `outward_normal` must have unit magnitude within `normal_unit_tol` (`1e-6` default), and `flux_vector`, `outward_normal`, and `control_volume` must share compatible coordinate frames (frame mismatches classify as `UNSUPPORTED`). Face-average constant-flux quadrature is assumed.
