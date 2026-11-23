"""Per-tenant and aggregate metrics for one simulation run.

Unfinished and rejected requests count as SLO violations and are excluded
from latency percentiles (their latency is censored), so `unfinished` must be
reported alongside the percentiles.
"""
import math


def percentile(values, q):
    """Nearest-rank percentile; None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


def jain_index(values):
    """Jain's fairness index, (sum x)^2 / (n * sum x^2), in [1/n, 1]."""
    values = [v for v in values if v is not None]
    if not values or not any(values):
        return None
    return sum(values) ** 2 / (len(values) * sum(v * v for v in values))


def summarize(result, scenario):
    by_tenant = {}
    all_e2e = []
    total_violations = total_requests = 0
    for spec in scenario.tenants:
        rs = [r for r in result.requests if r.tenant == spec.name]
        done = [r for r in rs if r.finished_at is not None]
        e2e = [r.finished_at - r.arrival for r in done]
        ttft = [r.first_token_at - r.arrival for r in rs if r.first_token_at is not None]
        met = sum(1 for x in e2e if x <= spec.slo_latency)
        # Service is counted only up to the arrival horizon (including tokens
        # of still-running requests) so the post-horizon drain, in which every
        # backlog is eventually cleared, does not mask unequal service.
        served = result.tokens_in_horizon[spec.name]
        demand = sum(r.output_tokens for r in rs)
        all_e2e.extend(e2e)
        total_violations += len(rs) - met
        total_requests += len(rs)
        by_tenant[spec.name] = {
            "requests": len(rs), "completed": len(done),
            "unfinished": len(rs) - len(done),
            "rejected": sum(r.rejected for r in rs),
            "slo_attainment": met / len(rs) if rs else None,
            "e2e_p50": percentile(e2e, 50), "e2e_p95": percentile(e2e, 95),
            "e2e_p99": percentile(e2e, 99),
            "ttft_p50": percentile(ttft, 50), "ttft_p99": percentile(ttft, 99),
            "output_tokens_in_horizon": served,
            "weighted_service": served / spec.weight,
            "demand_tokens": demand,
            "served_fraction": served / demand if demand else None,
        }
    output_tokens = sum(r.generated for r in result.requests)
    return {
        "output_tokens_per_s": output_tokens / result.end_time if result.end_time else 0.0,
        "e2e_p95": percentile(all_e2e, 95), "e2e_p99": percentile(all_e2e, 99),
        "slo_violation_rate": total_violations / total_requests if total_requests else None,
        "unfinished": sum(t["unfinished"] for t in by_tenant.values()),
        "jain_slo_attainment": jain_index([t["slo_attainment"] for t in by_tenant.values()]),
        # Meaningful only when tenants are backlogged (overload); below
        # saturation, service equals demand and this index reflects demand.
        "jain_weighted_service": jain_index([t["weighted_service"] for t in by_tenant.values()]),
        # Fraction of each tenant's requested output served within the horizon.
        "jain_served_fraction": jain_index([t["served_fraction"] for t in by_tenant.values()]),
        "scheduler_us_per_iteration": (1e6 * result.scheduler_seconds / result.iterations
                                       if result.iterations else None),
        "peak_kv_tokens": result.peak_kv,
        "end_time": result.end_time,
        "tenants": by_tenant,
    }


def bargaining_outcome(summary, disagreement, scenario):
    """Ex-post bargaining view of a run against the static-partition run.

    Realized utility is per-tenant SLO attainment. Tenants that already attain
    every SLO under the partition cannot gain and are excluded, as in the
    bargaining formulation. `ir_violations` counts tenants left strictly worse
    off than under the disagreement outcome (individual rationality).
    """
    gains, welfare = {}, 0.0
    for spec in scenario.tenants:
        u = summary["tenants"][spec.name]["slo_attainment"]
        d = disagreement["tenants"][spec.name]["slo_attainment"]
        if u is None or d is None:
            continue
        gains[spec.name] = u - d
        if d < 1:
            welfare = (welfare + spec.weight * math.log(u - d)
                       if welfare is not None and u > d else None)
    return {
        "gain_over_disagreement": gains,
        "min_gain": min(gains.values()) if gains else None,
        "ir_violations": sum(g < 0 for g in gains.values()),
        "nash_welfare": welfare,
    }
