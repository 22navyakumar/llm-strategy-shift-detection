# Phase 3: Experiments

**Status:** Not started  
**Target:** November 29 – December 3, 2026

## Objective

Characterize when the bargaining policy improves or worsens the
fairness–latency–throughput trade-off relative to the baselines, and quantify
its vulnerability to strategic misreporting.

## Work plan

### A. Sweeps (matched seeds, all five policies)

- [ ] Offered load (`--load-scale`), including overload.
- [ ] Tenant count and workload mix.
- [ ] Request length and burstiness.
- [ ] SLO strictness.
- [ ] GPU KV-cache capacity and batch limit.
- [ ] Pareto plots: aggregate throughput against Jain's index; p99 latency
  against SLO attainment.
- [ ] Decide the number of seeds and report mean with 95% intervals
  (seed = unit of replication).

### B. Strategic misreporting (instructor feedback item 2)

- [ ] Define the misreporting levers: inflated weight / urgency (SLO), inflated
  demand, inflated `max_output`.
- [ ] For each policy, compute a deviating tenant's **gain from misreporting**
  (its true utility when lying minus when truthful) and the change in total
  welfare and fairness.
- [ ] Verify empirically that DRF shows no profitable misreport in our model,
  and document any case where the simulator's dynamics break the theoretical
  strategy-proofness assumptions.
- [ ] Search over misreport magnitude to find each tenant's best response.

### C. Optional: Kelly mechanism benchmark (feedback item 3)

- [ ] Tenants bid; shares are proportional to bids; compute the Nash
  equilibrium of the bidding game and its efficiency loss against the
  25% worst-case bound of Johari & Tsitsiklis (2004).

## Exit criteria

- [ ] All result files regenerate from documented commands.
- [ ] Figures for the presentation are produced by scripts.
