# Phase 2: Weighted Nash-bargaining scheduler

**Status:** Complete, pending review  
**Started / completed:** November 22, 2026

## Objective

Specify and implement the proposed policy: each epoch, choose service shares
x maximizing Σᵢ wᵢ log(Uᵢ(x) − dᵢ) over the feasible set F, then map the shares
to admission decisions in the Phase 1 simulator.

## Completed work

### A. Formulation — [`docs/formulation.md`](../formulation.md)

- [x] Resources: batch slots and KV tokens, combined as a scalar dominant share.
- [x] Uᵢ(x) = min(xᵢ, nᵢ)/nᵢ, the fraction of SLO-required capacity, where the
  need nᵢ is a Little's-law fluid estimate from reported rate, lengths and SLO
  plus the observed backlog.
- [x] dᵢ = utility of an equal static partition, mᵢ = min(1/N, nᵢ).
- [x] Equivalence to weighted proportional fairness (Kelly, Maulloo & Tan
  1998) when mᵢ = 0 and caps do not bind; KKT conditions and shadow price.
- [x] Information model: reported specs (misreportable) versus observed
  queue (not misreportable).

### B. Implementation — [`llmsched/bargaining.py`](../../llmsched/bargaining.py)

- [x] Exact water-filling solver returning shares and the shadow price.
- [x] `NashBargaining` policy: re-solves every epoch (1 s); enforces shares as
  guarantees with borrowing of unreserved capacity; accepts `reports` for
  the Phase 3 misreporting experiment and a `headroom` multiplier.
- [x] `StaticPartition` policy ([`policies.py`](../../llmsched/policies.py)),
  the disagreement outcome.
- [x] Ex-post bargaining metrics against the partition on the same seed:
  per-tenant gain, individual-rationality violations, Nash welfare
  ([`metrics.py`](../../llmsched/metrics.py)).
- [x] Policy registry including all six policies
  ([`registry.py`](../../llmsched/registry.py)).

### C. Verification — [`tests/test_bargaining.py`](../../tests/test_bargaining.py)

- [x] Weighted proportional fairness with zero disagreement; weighted split
  of surplus; caps releasing surplus; zero price when needs are met; the
  degenerate no-surplus case.
- [x] KKT conditions, Pareto efficiency (Σx = 1 under contention), and
  individual rationality (xᵢ ≥ mᵢ) on a 4-tenant instance.
- [x] Solver at least as good as every feasible point of a 0.005 grid on
  four 3-tenant instances.
- [x] Dispatch: no borrowing of reserved capacity; borrowing of unclaimed
  capacity; most-underserved first; reports and headroom change need.
- [x] 32 tests pass in total.

## Results (synthetic, 10 seeds from 20261122)

[`results/phase2_mixed_3tenant_load1.0.json`](../../results/phase2_mixed_3tenant_load1.0.json),
[`results/phase2_mixed_3tenant_load1.5.json`](../../results/phase2_mixed_3tenant_load1.5.json)

| Load | Policy | SLO violation | Output tok/s | SLO attainment chat / code / batch | Tenants worse than partition |
| --- | --- | --- | --- | --- | --- |
| 1.0× | FCFS | 0.346 | 702 | 0.57 / 0.55 / 1.00 | 1.6 |
| 1.0× | Static priority | **0.122** | 705 | 0.90 / 0.74 / 0.99 | 1.1 |
| 1.0× | Weighted fair | 0.166 | 705 | 0.89 / 0.62 / 1.00 | 1.6 |
| 1.0× | DRF | 0.154 | 706 | 0.90 / 0.62 / 0.99 | 1.4 |
| 1.0× | Partition (disagreement) | 0.136 | 620 | 0.96 / 0.60 / 0.95 | 0 |
| 1.0× | **Nash bargaining** | 0.151 | 698 | 0.91 / 0.62 / 0.99 | 1.3 |
| 1.5× | FCFS | 0.715 | 792 | 0.18 / 0.15 / 0.73 | 1.9 |
| 1.5× | Static priority | **0.337** | 799 | 0.85 / 0.37 / 0.56 | 1.6 |
| 1.5× | Weighted fair | 0.363 | 800 | 0.84 / 0.26 / 0.66 | 1.8 |
| 1.5× | DRF | 0.362 | 800 | 0.85 / 0.26 / 0.60 | 1.9 |
| 1.5× | Partition (disagreement) | 0.344 | 660 | 0.94 / 0.31 / 0.40 | 0 |
| 1.5× | **Nash bargaining** | 0.357 | 766 | 0.88 / 0.30 / 0.52 | 1.6 |

Scheduler overhead is under 2 µs per iteration for every policy, including
the bargaining solve.

## Findings

1. **The bargaining policy is an intermediate point on a trade-off.** It
   protects `chat` and `code` better than DRF and weighted fair sharing at
   1.5× load, at a 4% throughput cost, but it does not beat static priority.
   Static priority is strong here because its classes were assigned in SLO
   order (chat > code > batch); this alignment is a scenario choice, and Phase
   3 should include a scenario where priorities and SLOs disagree.
2. **The disagreement point is strong.** The equal partition gives the best
   `chat` attainment of any policy, because it never lets long `batch`
   requests occupy `chat`'s memory. It pays for this with 12–18% lower
   throughput. Every work-conserving policy, including ours, leaves at least
   one tenant (usually `chat`) worse off than the partition on most seeds, so
   ex-post Nash welfare is undefined on all seeds.
3. **Reservation, not ordering, is what matters without preemption.** The
   variant that used bargained shares only to order admissions matched DRF
   to within 0.002 in SLO violation rate.
4. **Headroom trades throughput for protection.** In an exploratory sweep
   (h = 1–4), raising h moved the policy from DRF-like (766 tok/s, chat 0.88)
   toward partition-like (680 tok/s, chat 0.94) at 1.5× load, but no value made
   every tenant better off than the partition. A formal sweep belongs in
   Phase 3.

## Decision log

| Date | Decision | Rationale |
| --- | --- | --- |
| 2026-11-22 | Uᵢ = fraction of SLO-required dominant share; dᵢ = equal-partition utility. | Proposed in Phase 1 review; gives a closed-form solution and the Kelly link. |
| 2026-11-22 | Enforce shares as guarantees with borrowing. | Ordering-only dispatch was indistinguishable from DRF (finding 3). |
| 2026-11-22 | Keep h = 1 as the default rather than tuning it. | Tuning on the evaluation scenario would overfit; h is swept in Phase 3. |
| 2026-11-22 | Ex-post utility = SLO attainment, reference = partition on the same seed. | Makes individual rationality directly testable. |

## Open questions for Phase 3

- [ ] Is the fluid need estimate too low for bursty tenants? Consider a
  variance-aware need (e.g. a peak-rate or queueing-delay term) and compare
  it against a plain headroom sweep.
- [ ] Epoch-length sensitivity (0.25–5 s).
- [ ] A scenario where priority classes do not follow SLO tightness.

## Exit criteria

- [x] Policy runs on the same traces as the four baselines.
- [x] Solver matches closed-form cases and brute force within tolerance.
- [x] Formulation is written in report-ready form.
- [ ] Reviewed by Navya and committed.
