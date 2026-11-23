"""Baseline admission policies.

A policy chooses which backlogged tenant's head-of-line request to admit next.
Within a tenant, requests are always served in arrival order.
"""


class Policy:
    name = "base"

    def reset(self, state):
        pass

    def on_arrival(self, request, queues, state):
        pass

    def on_admit(self, request, state):
        pass

    def on_token(self, request, state):
        pass

    def on_iteration(self, duration, state):
        pass

    def pick(self, candidates, queues, state):
        raise NotImplementedError


def _head_arrival(queues, name):
    return queues[name][0].arrival


class FCFS(Policy):
    """Global first-come, first-served across tenants."""
    name = "fcfs"

    def pick(self, candidates, queues, state):
        return min(candidates, key=lambda n: _head_arrival(queues, n))


class StaticPriority(Policy):
    """Strict priority by tenant class, FCFS within a class."""
    name = "priority"

    def pick(self, candidates, queues, state):
        return min(candidates, key=lambda n: (-state.tenants[n].priority,
                                              _head_arrival(queues, n)))


class WeightedFair(Policy):
    """Weighted fair sharing of token service (Virtual Token Counter style).

    Each tenant's counter grows by its weighted token service divided by its
    weight; the backlogged tenant with the smallest counter is served next. A
    tenant returning from idle is lifted to the smallest backlogged counter so it
    cannot bank credit while idle (Sheng et al., OSDI 2024).
    """
    name = "wfq"

    def __init__(self, input_cost=1.0, output_cost=2.0):
        self.input_cost = input_cost
        self.output_cost = output_cost

    def reset(self, state):
        self.counter = {name: 0.0 for name in state.tenants}

    def on_arrival(self, request, queues, state):
        name = request.tenant
        if len(queues[name]) == 1 and state.running_by_tenant[name] == 0:
            others = [self.counter[n] for n, q in queues.items() if q and n != name]
            if others:
                self.counter[name] = max(self.counter[name], min(others))

    def on_admit(self, request, state):
        self.counter[request.tenant] += (self.input_cost * request.prompt_tokens
                                         / state.tenants[request.tenant].weight)

    def on_token(self, request, state):
        self.counter[request.tenant] += (self.output_cost
                                         / state.tenants[request.tenant].weight)

    def pick(self, candidates, queues, state):
        return min(candidates, key=lambda n: (self.counter[n], _head_arrival(queues, n)))


class DRF(Policy):
    """Weighted Dominant Resource Fairness over batch slots and KV cache.

    Resources are compute (batch slots) and memory (KV-cache tokens). The
    backlogged tenant with the lowest weighted dominant share is served next,
    i.e. progressive filling as in Ghodsi et al. (NSDI 2011).
    """
    name = "drf"

    def dominant_share(self, name, state):
        gpu = state.gpu
        share = max(state.running_by_tenant[name] / gpu.max_batch,
                    state.kv_by_tenant[name] / gpu.kv_capacity_tokens)
        return share / state.tenants[name].weight

    def pick(self, candidates, queues, state):
        return min(candidates, key=lambda n: (self.dominant_share(n, state),
                                              _head_arrival(queues, n)))


def request_dominant_share(request, gpu):
    return max(1 / gpu.max_batch, request.kv_reservation / gpu.kv_capacity_tokens)


class StaticPartition(Policy):
    """Equal static partition: each tenant may use at most 1/N of every resource.

    Not work-conserving: idle partitions are wasted. This is the disagreement
    outcome of the bargaining formulation (what a tenant can secure without
    agreement). A tenant with nothing running may always admit one request so
    that a request larger than its partition cannot deadlock.
    """
    name = "partition"

    def pick(self, candidates, queues, state):
        gpu, limit = state.gpu, 1 / len(state.tenants)
        eligible = []
        for n in candidates:
            head = queues[n][0]
            after = max((state.running_by_tenant[n] + 1) / gpu.max_batch,
                        (state.kv_by_tenant[n] + head.kv_reservation) / gpu.kv_capacity_tokens)
            if after <= limit or state.running_by_tenant[n] == 0:
                eligible.append(n)
        return min(eligible, key=lambda n: _head_arrival(queues, n)) if eligible else None


POLICIES = {cls.name: cls for cls in (FCFS, StaticPriority, WeightedFair, DRF,
                                      StaticPartition)}
