# Conservation Theory

EVVE v0.3.0 evaluates the integral control-volume conservation equation:

```
d/dt ∫_V q dV + ∮_∂V F · n dA = ∫_V s dV
```

Written in terms of integrated rates:

```
R = storage_rate + net_outward_flux - net_source_rate
```

## Mandatory Sign Convention

- **Boundary flux:** Positive = outward transport; Negative = inward transport.
- **Source term:** Positive = generation/addition inside `V`; Negative = consumption/removal.
- **Storage rate:** Positive = accumulation inside `V`; Negative = depletion.

Supported conserved quantity families are `mass` (`kg/s`, `g/s`), `energy` (`W`, `kW`, `J/s`, `kJ/s`), and generic `scalar` (`1/s`). Algebraic closure does not establish thermodynamic completeness or physical validation.
