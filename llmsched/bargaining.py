"""Weighted Nash-bargaining scheduler.

Formulation (see docs/formulation.md). Each epoch, tenant i has a need nᵢ,
the dominant share of the GPU it requires to meet its SLO, and a disagreement
share mᵢ = min(1/N, nᵢ), what it could secure from an equal static partition.
Its utility from a dominant share xᵢ is Uᵢ(x) = min(xᵢ, nᵢ) / nᵢ, and the
disagreement utility is dᵢ = Uᵢ(mᵢ). The scheduler solves

    max_x  Σᵢ wᵢ log(Uᵢ(x) − dᵢ)   s.t.  Σᵢ xᵢ ≤ 1,  mᵢ ≤ xᵢ ≤ nᵢ.

On the uncapped region log(Uᵢ − dᵢ) = log(xᵢ − mᵢ) − log nᵢ, so the solution
is weighted water-filling of the surplus above the disagreement point:
xᵢ = min(nᵢ, mᵢ + wᵢ/λ), where λ is the shadow price of capacity. With mᵢ = 0
and no caps this is weighted proportional fairness, xᵢ = wᵢ / Σⱼ wⱼ (Kelly,
Maulloo & Tan, 1998). Tenants with nᵢ ≤ 1/N already obtain dᵢ = 1 and cannot
gain, so they are fixed at their need and excluded from the bargaining.

Dispatch treats the shares as guarantees: a tenant may exceed xᵢ only by
borrowing capacity that no tenant's share reserves. Among eligible tenants it
admits the one whose dominant share after admission is smallest relative to
xᵢ (DRF-style progressive filling with the bargained shares as weights).
Because requests are not preempted, holding headroom for tenants whose
shares are unused is what protects latency-sensitive tenants.
"""
import math

from llmsched.policies import Policy, _head_arrival, request_dominant_share

EPS = 1e-12


def nash_bargaining_shares(needs, weights, disagreement, capacity=1.0):
    """Solve the weighted Nash bargaining problem with linear capped utilities.

    Returns (shares, shadow_price). The shadow price λ satisfies
    wᵢ / (xᵢ − mᵢ) = λ for every tenant strictly between its disagreement share
    and its need; it is 0 when every need is met.
    """
    if any(m > n + EPS for m, n in zip(disagreement, needs)):
        raise ValueError("Disagreement share cannot exceed need")
    if sum(disagreement) > capacity + EPS:
        raise ValueError("Disagreement point is infeasible")
    if any(w <= 0 for w in weights):
        raise ValueError("Weights must be positive")
    shares = list(disagreement)
    active = [i for i, (m, n) in enumerate(zip(disagreement, needs)) if n > m + EPS]
    budget = capacity - sum(disagreement)
    while active:
        total_w = sum(weights[i] for i in active)
        capped = [i for i in active
                  if disagreement[i] + weights[i] / total_w * budget >= needs[i] - EPS]
        if not capped:
            for i in active:
                shares[i] = disagreement[i] + weights[i] / total_w * budget
            return shares, total_w / budget if budget > EPS else math.inf
        for i in capped:
            budget -= needs[i] - disagreement[i]
            shares[i] = needs[i]
            active.remove(i)
    return shares, 0.0


def nash_product(shares, needs, weights, disagreement):
    """Σ wᵢ log(Uᵢ − dᵢ) over bargaining tenants (those with nᵢ > mᵢ)."""
    total = 0.0
    for x, n, w, m in zip(shares, needs, weights, disagreement):
        if n > m + EPS:
            gain = (min(x, n) - m) / n
            if gain <= 0:
                return -math.inf
            total += w * math.log(gain)
    return total


class NashBargaining(Policy):
    """Re-solves the bargaining problem every `epoch` seconds of simulated time.

    `reports` optionally replaces the tenant specs the scheduler believes
    (rate, lengths, SLO, weight); the simulator still generates the true trace.
    The queue backlog is observed directly and cannot be misreported.
    With `reserve=False` the shares only order admissions (fully
    work-conserving); this variant behaved almost identically to DRF.
    `headroom` multiplies every need, trading throughput for burst protection.
    """
    name = "nash"

    def __init__(self, epoch=1.0, reports=None, smoothing=0.05, reserve=True,
                 headroom=1.0):
        self.epoch = epoch
        self.reserve = reserve
        self.headroom = headroom
        self.reports = reports
        self.smoothing = smoothing

    def reset(self, state):
        self.specs = dict(state.tenants)
        if self.reports:
            self.specs.update(self.reports)
        self.names = list(state.tenants)
        self.iteration_s = state.gpu.weights_read_s
        self.next_solve = -math.inf
        self.targets = {n: 1 / len(self.names) for n in self.names}
        self.history = []

    def on_iteration(self, duration, state):
        self.iteration_s += self.smoothing * (duration - self.iteration_s)

    def need(self, name, queues, state):
        """Dominant share tenant `name` needs to meet its SLO (fluid estimate).

        Required request throughput is the reported arrival rate plus draining
        the current backlog within one SLO; by Little's law each request then
        occupies its dominant share for about output_mean iterations.
        """
        spec, gpu = self.specs[name], state.gpu
        backlog = len(queues[name]) + state.running_by_tenant[name]
        if backlog == 0 and spec.rate <= 0:
            return 0.0
        throughput = spec.rate + backlog / spec.slo_latency
        residence = spec.output_mean * self.iteration_s
        per_request = max(1 / gpu.max_batch,
                          (spec.prompt_mean + spec.max_output) / gpu.kv_capacity_tokens)
        return min(1.0, self.headroom * throughput * residence * per_request)

    def solve(self, queues, state):
        needs = [self.need(n, queues, state) for n in self.names]
        weights = [self.specs[n].weight for n in self.names]
        disagreement = [min(1 / len(self.names), x) for x in needs]
        shares, price = nash_bargaining_shares(needs, weights, disagreement)
        self.targets = dict(zip(self.names, shares))
        self.history.append({"t": state.now, "needs": needs, "shares": shares,
                             "shadow_price": price})

    def pick(self, candidates, queues, state):
        if state.now >= self.next_solve:
            self.solve(queues, state)
            self.next_solve = state.now + self.epoch
        gpu = state.gpu
        usage = {n: max(state.running_by_tenant[n] / gpu.max_batch,
                        state.kv_by_tenant[n] / gpu.kv_capacity_tokens)
                 for n in self.names}
        # Shares are guarantees: capacity inside another tenant's unused share
        # is held for it, and a tenant may exceed its own share only by
        # borrowing capacity that no share reserves.
        unclaimed = 1 - sum(max(usage[n], self.targets[n]) for n in self.names)
        eligible = []
        for n in candidates:
            after = usage[n] + request_dominant_share(queues[n][0], gpu)
            growth = after - max(usage[n], self.targets[n])
            if not self.reserve or growth <= unclaimed + EPS or state.running_by_tenant[n] == 0:
                eligible.append((after / max(self.targets[n], EPS),
                                 _head_arrival(queues, n), n))
        return min(eligible)[2] if eligible else None
