# Proposal summary and instructor feedback

## Proposal (submitted October 17, 2026)

**Question.** Can a game-theoretic scheduling policy improve the
fairness–latency trade-off of shared GPU inference under dynamic,
heterogeneous demand while preserving competitive aggregate throughput?

**Model.** N tenants share simulated GPU capacity over discrete scheduling
epochs. Tenant i has arrival rate λᵢ, prompt/output length distributions and an
SLO. The scheduler allocates feasible service shares x and admission/batch
priority. The proposed policy solves, each epoch,

    max_{x ∈ F}  Σᵢ wᵢ log(Uᵢ(x) − dᵢ)   s.t.  Uᵢ(x) > dᵢ,

where F encodes GPU compute and KV-cache capacity, wᵢ are bargaining weights,
and dᵢ are explicitly defined disagreement utilities.

**Baselines.** FCFS, round-robin / weighted fair sharing, static priority, DRF.

**Metrics.** Output tokens/s, p95/p99 end-to-end latency, SLO violation rate,
per-tenant service, Jain's fairness index, scheduler overhead, a
bargaining-welfare measure, and Pareto plots of throughput against fairness.

**Experiments.** Vary tenant count, offered load, request lengths, burstiness,
SLO strictness and GPU/KV capacity, with matched seeded traces. Run a separate
stress test in which tenants inflate their reported urgency or demand.

## Instructor feedback to act on

1. **Proportional fairness.** Maximizing Σ wᵢ log Uᵢ is weighted proportional
   fairness, which links the scheduler to Kelly's rate-control framework
   (Kelly, Maulloo & Tan, 1998). → Phase 2: state this equivalence formally and
   use it to interpret the allocation (shadow prices / KKT conditions).
2. **Mechanism design.** DRF is strategy-proof; a bargaining allocation based on
   reported utilities generally is not. → Phase 3: measure each tenant's
   *gain from misreporting* and the resulting efficiency and fairness loss,
   for DRF and for the bargaining policy.
3. **Price of anarchy.** If tenants bid for shares, the Kelly mechanism's
   efficiency-loss bound (at most 25%, Johari & Tsitsiklis, 2004) is a
   benchmark. → Phase 3 optional extension.

Additional references suggested: Sheng et al., "Fairness in Serving Large
Language Models," OSDI 2024 (Virtual Token Counter, which our weighted fair
sharing baseline follows), and Kwon et al., PagedAttention, SOSP 2023.
