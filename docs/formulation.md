# Bargaining formulation

Report-ready statement of the scheduler implemented in
[`llmsched/bargaining.py`](../llmsched/bargaining.py).

## Players, resources, and shares

N tenants share one GPU with two resources: batch slots (capacity B) and
KV-cache tokens (capacity K). A request r reserves one slot and
ρ(r) = prompt(r) + max_output(r) KV tokens for its lifetime, so its
**dominant share** is s(r) = max(1/B, ρ(r)/K). Tenant i's allocation is a
scalar dominant share xᵢ ∈ [0, 1], with feasibility approximated by
Σᵢ xᵢ ≤ 1. (Summing dominant shares is conservative when tenants are
dominated by different resources; in our scenarios the KV cache dominates
for every tenant.)

## Need

At each epoch (1 s of simulated time) the scheduler estimates the dominant
share tenant i needs to meet its SLO, using a fluid approximation and
Little's law:

    nᵢ = min(1, h · (λᵢ + Qᵢ / Sᵢ) · ōᵢ τ · max(1/B, (p̄ᵢ + oᵢᵐᵃˣ)/K))

- λᵢ, p̄ᵢ, ōᵢ, oᵢᵐᵃˣ, Sᵢ: tenant i's **reported** arrival rate, mean prompt
  length, mean output length, max output, and latency SLO;
- Qᵢ: its observed backlog (queued + running), which cannot be misreported;
- τ: an exponentially smoothed measurement of iteration time, so ōᵢτ is a
  request's residence time;
- h ≥ 1: headroom multiplier (default 1).

λᵢ + Qᵢ/Sᵢ is the request throughput needed to keep up with arrivals and
clear the backlog within one SLO.

## Utilities and disagreement point

    Uᵢ(x) = min(xᵢ, nᵢ) / nᵢ                 (fraction of SLO-required capacity)
    mᵢ   = min(1/N, nᵢ)                       (equal static partition share)
    dᵢ   = Uᵢ(mᵢ)                              (disagreement utility)

The disagreement outcome is what each tenant can secure without agreement:
an equal, non-work-conserving partition of the GPU. It is implemented as the
`partition` policy and used as the ex-post reference for every policy.

## Bargaining problem and solution

    max_x  Σᵢ wᵢ log(Uᵢ(x) − dᵢ)   s.t.  Σᵢ xᵢ ≤ 1,   mᵢ ≤ xᵢ ≤ nᵢ

Tenants with nᵢ ≤ 1/N have dᵢ = 1 and cannot gain; they receive xᵢ = nᵢ and
are excluded. For the rest, on the uncapped region,

    log(Uᵢ − dᵢ) = log(xᵢ − mᵢ) − log nᵢ,

so the nᵢ normalization only adds a constant, a direct consequence of the Nash
solution's invariance to affine utility transformations. The KKT conditions
give, with λ the multiplier on capacity,

    wᵢ / (xᵢ − mᵢ) = λ   ⇒   xᵢ = min(nᵢ, mᵢ + wᵢ/λ),

a weighted water-filling of the surplus 1 − Σ mᵢ above the disagreement
point. λ is the **shadow price** of GPU capacity; it is 0 when every need
is met.

**Proportional fairness (Kelly).** With mᵢ = 0 and no binding caps the
problem is max Σ wᵢ log xᵢ, whose solution xᵢ = wᵢ/Σⱼwⱼ is weighted
proportional fairness: the allocation in Kelly, Maulloo & Tan (1998) where a
user paying wᵢ at shadow price λ receives rate wᵢ/λ. Our scheduler is that
allocation applied to the surplus above an explicit disagreement point,
with per-tenant caps at need.

The solver is exact (finite water-filling, at most N rounds) and is checked
against KKT conditions and a brute-force grid search in
[`tests/test_bargaining.py`](../tests/test_bargaining.py).

## Dispatch

Shares are enforced as **guarantees with borrowing**. Let uⱼ be tenant j's
current dominant share. Capacity not reserved by any share is
U = 1 − Σⱼ max(uⱼ, xⱼ). Tenant i may admit its head request r if the
admission increases its reservation max(uᵢ, xᵢ) by at most U (or if it has
nothing running). Among eligible tenants, the one with the smallest
(uᵢ + s(r)) / xᵢ is admitted: DRF-style progressive filling with the
bargained shares as weights.

Why guarantees: requests are not preempted, so a work-conserving scheduler
lets long `batch` requests fill idle KV memory and hold it for many seconds,
leaving no room when latency-sensitive traffic arrives. A variant that used
the shares only to order admissions (`reserve=False`) was indistinguishable
from DRF.

## Ex-post evaluation

Realized utility is per-tenant SLO attainment. For each seed we run the
`partition` policy on the same trace and report, for every policy, each
tenant's gain over it, the number of tenants made strictly worse off
(individual-rationality violations), and the Nash welfare Σ wᵢ log(gain)
when every tenant that can gain does.

## Information and incentives

The scheduler uses reported (λ, p̄, ō, oᵐᵃˣ, S, w) and observed Qᵢ. A tenant
can raise its need, and hence its share, by over-reporting λ or ō or
under-reporting S, and can raise both its need and its actual reservation
by inflating oᵐᵃˣ. Unlike DRF, which allocates on observed usage, the
bargaining policy is therefore not expected to be strategy-proof; Phase 3
measures the gain from misreporting.
