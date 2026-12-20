# Latin Hypercube Sampling, Halton QMC & Randomized QMC

EVVE v0.6.0 supports four explicit sampling strategies in `MonteCarloPolicy.sampling_strategy`:
1. **`pseudorandom`**: Standard MT19937 pseudorandom sampling.
2. **`lhs`**: Stratified Latin Hypercube Sampling across `[0, 1]^d` with independent per-dimension permutation.
3. **`qmc_halton`**: Deterministic prime-base Halton radical-inverse low-discrepancy sequence (`mcse` is `None` because a single deterministic sequence has no random sampling variance).
4. **`rqmc_halton`**: Cranley-Patterson randomly shifted Halton replicates (`num_replicates` independent shifts), producing an unbiased replicate-based `mcse = std(replicate_means) / sqrt(R)`.
