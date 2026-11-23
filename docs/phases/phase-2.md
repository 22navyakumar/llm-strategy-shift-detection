# Phase 2: Weighted Nash-bargaining scheduler

**Status:** Not started  
**Target:** November 24–29, 2026

## Objective

Specify and implement the proposed policy: each epoch, choose service shares
x maximizing Σᵢ wᵢ log(Uᵢ(x) − dᵢ) over the feasible set F, then map the shares
to admission decisions in the Phase 1 simulator.

## Work plan

### A. Formulation (write down before coding)

- [ ] Define the resource vector per tenant: batch slots (compute) and KV
  tokens (memory), with capacity constraints forming F.
- [ ] Define Uᵢ(x): normalized combination of achieved throughput and SLO
  satisfaction, with a latency penalty. Document units and normalization.
- [ ] Define disagreement utility dᵢ (candidates: the utility tenant i
  receives under an equal static partition, or under FCFS, or zero).
- [ ] State the equivalence to weighted proportional fairness when dᵢ = 0 and
  Uᵢ is linear in the share (Kelly, Maulloo & Tan 1998), and derive the KKT
  conditions / shadow-price interpretation.
- [ ] Decide what information the policy uses (reported demand, SLO, weight),
  since this is what tenants can misreport in Phase 3.

### B. Implementation

- [ ] Epoch-level solver (stdlib projected gradient or closed-form water-filling
  where Uᵢ is linear; check whether a numerical library is needed).
- [ ] Dispatch layer: admit from the tenant furthest below its target share
  (deficit-based), reusing the Phase 1 `Policy` interface.
- [ ] Handle infeasible disagreement points (Uᵢ ≤ dᵢ for all feasible x).
- [ ] Bargaining-welfare metric Σ wᵢ log(Uᵢ − dᵢ) reported for every policy.

### C. Verification

- [ ] Unit tests against closed-form solutions: equal weights → equal shares;
  weights 1:3 → shares 1:3 when both are saturated; dᵢ shifts allocation as
  predicted.
- [ ] Check Pareto optimality and the bargaining axioms numerically on small
  instances.
- [ ] Measure scheduler overhead per epoch.

## Exit criteria

- [ ] Policy runs on the same traces as the four baselines.
- [ ] Solver matches closed-form cases within tolerance.
- [ ] Formulation section is written in report-ready form.
