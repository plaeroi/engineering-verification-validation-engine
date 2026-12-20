# Numerical Convergence Methodology

EVVE v0.2.0 separates two distinct numerical convergence concepts:

1. **Iterative convergence (`evve.core.convergence`):** Evaluates whether a discrete iterative solver's residual history satisfies declared reduction or absolute thresholds over iteration indices, and detects stagnation, oscillation, or divergence.
2. **Discretization / grid convergence (`evve.core.grid`):** Evaluates whether a Quantity of Interest (QoI) approaches a continuum limit as mesh or timestep spacing `h` is refined across three or more comparable levels.

Neither iterative convergence nor grid convergence establishes physical validation against experimental reality.
