"""Tenant specifications and seeded request traces.

Each tenant draws from its own RNG stream, seeded by (trace seed, tenant name),
so every policy sees an identical trace and changing one tenant's reported
parameters never perturbs another tenant's arrivals.
"""
import math
import random
from dataclasses import dataclass, field


@dataclass(frozen=True)
class TenantSpec:
    name: str
    rate: float                 # long-run mean arrivals per second
    prompt_mean: float          # mean prompt tokens (lognormal)
    output_mean: float          # mean output tokens (lognormal)
    max_output: int             # declared max_tokens; reserved in the KV cache
    slo_latency: float          # end-to-end latency objective, seconds
    weight: float = 1.0         # bargaining / fair-share weight w_i
    priority: int = 0           # larger is served first by static priority
    length_sigma: float = 0.6   # lognormal shape for both length draws
    max_prompt: int = 8192
    burst: dict | None = None   # {"mean_on": s, "mean_off": s} on/off arrivals


@dataclass
class Request:
    rid: int
    tenant: str
    arrival: float
    prompt_tokens: int
    output_tokens: int
    max_output: int
    admitted_at: float | None = None
    first_token_at: float | None = None
    finished_at: float | None = None
    generated: int = 0
    rejected: bool = False

    @property
    def kv_reservation(self):
        return self.prompt_tokens + self.max_output


@dataclass(frozen=True)
class Scenario:
    tenants: tuple[TenantSpec, ...]
    horizon: float                       # arrivals are generated on [0, horizon)
    drain_limit: float                   # simulation stops at this time
    gpu: dict = field(default_factory=dict)


def _lognormal_int(rng, mean, sigma, upper):
    mu = math.log(mean) - sigma ** 2 / 2   # keeps E[X] = mean before clipping
    return max(1, min(upper, round(rng.lognormvariate(mu, sigma))))


def _arrival_times(rng, spec, horizon):
    if spec.rate <= 0:
        return []
    if spec.burst is None:
        times, t = [], rng.expovariate(spec.rate)
        while t < horizon:
            times.append(t)
            t += rng.expovariate(spec.rate)
        return times
    # On/off modulated Poisson; the on-rate is scaled so the long-run mean
    # rate equals spec.rate and burstiness does not change offered load.
    on, off = spec.burst["mean_on"], spec.burst["mean_off"]
    on_rate = spec.rate * (on + off) / on
    times, t, is_on = [], 0.0, rng.random() < on / (on + off)
    while t < horizon:
        end = min(horizon, t + rng.expovariate(1 / (on if is_on else off)))
        if is_on:
            a = t + rng.expovariate(on_rate)
            while a < end:
                times.append(a)
                a += rng.expovariate(on_rate)
        t, is_on = end, not is_on
    return times


def generate_trace(scenario, seed):
    requests = []
    for spec in scenario.tenants:
        rng = random.Random(f"{seed}:{spec.name}")
        for arrival in _arrival_times(rng, spec, scenario.horizon):
            requests.append(Request(
                rid=-1, tenant=spec.name, arrival=arrival,
                prompt_tokens=_lognormal_int(rng, spec.prompt_mean, spec.length_sigma,
                                             spec.max_prompt),
                output_tokens=_lognormal_int(rng, spec.output_mean, spec.length_sigma,
                                             spec.max_output),
                max_output=spec.max_output))
    requests.sort(key=lambda r: (r.arrival, r.tenant))
    for i, r in enumerate(requests):
        r.rid = i
    return requests


def load_scenario(data):
    tenants = tuple(TenantSpec(**t) for t in data["tenants"])
    if len({t.name for t in tenants}) != len(tenants):
        raise ValueError("Tenant names must be unique")
    return Scenario(tenants=tenants, horizon=data["horizon"],
                    drain_limit=data.get("drain_limit", 3 * data["horizon"]),
                    gpu=data.get("gpu", {}))
