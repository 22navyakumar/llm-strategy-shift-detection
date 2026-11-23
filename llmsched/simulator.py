"""Iteration-level discrete-event simulator of one GPU with continuous batching.

Each iteration, the scheduler may admit waiting requests into the running
batch. Admitted requests run their prefill and emit their first token at the
end of that iteration; already-running requests emit one decode token. A request
reserves prompt + max_output KV-cache tokens on admission (no preemption) and
releases them when it finishes.

Cost constants are derived from published specifications by the roofline
model in `hardware.py` (Llama-2-7B FP16 on one A100-80GB by default). They are
an analytical estimate, not a measurement of a real serving engine.
"""
import time
from collections import deque
from dataclasses import dataclass

from llmsched.hardware import derive_costs

_DERIVED = derive_costs()


@dataclass(frozen=True)
class GPUSpec:
    kv_capacity_tokens: int = _DERIVED["kv_capacity_tokens"]
    max_batch: int = 256                  # vLLM default max_num_seqs
    max_prefill_tokens: int = 4096        # per-iteration prefill budget (assumed)
    weights_read_s: float = _DERIVED["weights_read_s"]
    per_kv_token_s: float = _DERIVED["per_kv_token_s"]
    per_token_compute_s: float = _DERIVED["per_token_compute_s"]

    @classmethod
    def from_config(cls, config):
        """Build from a scenario's "gpu" block: optional "roofline" arguments
        for derive_costs, then explicit field overrides."""
        config = dict(config)
        derived = derive_costs(**config.pop("roofline")) if "roofline" in config else {}
        return cls(**{**derived, **config})

    def iteration_time(self, decode_seqs, prefill_tokens, resident_kv_tokens):
        """Roofline: the larger of memory-bound and compute-bound time."""
        memory = self.weights_read_s + self.per_kv_token_s * resident_kv_tokens
        compute = self.per_token_compute_s * (decode_seqs + prefill_tokens)
        return max(memory, compute)


class ClusterState:
    """Read-only view of resource usage that policies may inspect."""

    def __init__(self, gpu, tenants):
        self.gpu = gpu
        self.tenants = {t.name: t for t in tenants}
        self.now = 0.0
        self.kv_used = 0
        self.running = 0
        self.kv_by_tenant = {t.name: 0 for t in tenants}
        self.running_by_tenant = {t.name: 0 for t in tenants}

    def fits(self, request):
        return self.kv_used + request.kv_reservation <= self.gpu.kv_capacity_tokens


@dataclass
class SimResult:
    requests: list
    end_time: float
    iterations: int
    scheduler_seconds: float
    peak_kv: int
    tokens_in_horizon: dict   # output tokens emitted by t <= horizon, per tenant


def simulate(requests, scenario, policy, gpu=None):
    gpu = gpu or GPUSpec.from_config(scenario.gpu)
    state = ClusterState(gpu, scenario.tenants)
    policy.reset(state)
    pending = deque(sorted(requests, key=lambda r: (r.arrival, r.rid)))
    queues = {t.name: deque() for t in scenario.tenants}
    running = []
    t, iterations, sched_s, peak_kv = 0.0, 0, 0.0, 0
    tokens_in_horizon = {t.name: 0 for t in scenario.tenants}

    while t <= scenario.drain_limit:
        while pending and pending[0].arrival <= t:
            r = pending.popleft()
            queues[r.tenant].append(r)
            policy.on_arrival(r, queues, state)
        if not running and not any(queues.values()):
            if not pending:
                break
            t = pending[0].arrival
            continue

        state.now = t
        started = time.perf_counter()
        admitted, prefill = [], 0
        while state.running < gpu.max_batch:
            candidates = [name for name, q in queues.items() if q]
            if not candidates:
                break
            name = policy.pick(candidates, queues, state)
            if name is None:
                break
            r = queues[name][0]
            if r.kv_reservation > gpu.kv_capacity_tokens:
                queues[name].popleft()        # can never fit; record and move on
                r.rejected = True
                continue
            # Blocking admission: if the chosen head does not fit, stop rather
            # than skip it, so large requests cannot be starved by small ones.
            if not state.fits(r) or (admitted and prefill + r.prompt_tokens
                                     > gpu.max_prefill_tokens):
                break
            queues[name].popleft()
            r.admitted_at = t
            prefill += r.prompt_tokens
            state.kv_used += r.kv_reservation
            state.kv_by_tenant[name] += r.kv_reservation
            state.running += 1
            state.running_by_tenant[name] += 1
            admitted.append(r)
            policy.on_admit(r, state)
        sched_s += time.perf_counter() - started
        running.extend(admitted)
        if not running:
            # Nothing admissible now (should not occur with an empty GPU).
            if not pending:
                break
            t = max(t, pending[0].arrival)
            continue

        peak_kv = max(peak_kv, state.kv_used)
        resident_kv = sum(r.prompt_tokens + r.generated for r in running)
        dt = gpu.iteration_time(len(running) - len(admitted), prefill, resident_kv)
        t += dt
        iterations += 1
        policy.on_iteration(dt, state)
        still_running = []
        for r in running:
            r.generated += 1
            if t <= scenario.horizon:
                tokens_in_horizon[r.tenant] += 1
            if r.first_token_at is None:
                r.first_token_at = t
            policy.on_token(r, state)
            if r.generated >= r.output_tokens:
                r.finished_at = t
                state.kv_used -= r.kv_reservation
                state.kv_by_tenant[r.tenant] -= r.kv_reservation
                state.running -= 1
                state.running_by_tenant[r.tenant] -= 1
            else:
                still_running.append(r)
        running = still_running

    return SimResult(requests=list(requests), end_time=t, iterations=iterations,
                     scheduler_seconds=sched_s, peak_kv=peak_kv,
                     tokens_in_horizon=tokens_in_horizon)
