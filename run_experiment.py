"""Run every scheduling policy on matched seeded traces of one scenario.

Example:
  python3 run_experiment.py config/scenarios/mixed_3tenant.json --seeds 5
  python3 run_experiment.py config/scenarios/mixed_3tenant.json --policies fcfs drf \
      --out results/mixed_3tenant.json

Each seed's trace is regenerated per policy, so all policies see identical
requests. Results are synthetic simulator outputs, not GPU measurements.
"""
import argparse
import json
import statistics
from pathlib import Path

from llmsched.metrics import summarize
from llmsched.policies import POLICIES
from llmsched.simulator import simulate
from llmsched.workload import generate_trace, load_scenario

AGGREGATED = ("output_tokens_per_s", "e2e_p95", "e2e_p99", "slo_violation_rate",
              "jain_slo_attainment", "jain_weighted_service", "jain_served_fraction",
              "unfinished", "scheduler_us_per_iteration")


def _mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"mean": statistics.fmean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else 0.0, "n": len(values)}


def run(scenario_data, policies, seed_start, n_seeds, load_scale=1.0):
    scaled = {**scenario_data, "tenants": [{**t, "rate": t["rate"] * load_scale}
                                           for t in scenario_data["tenants"]]}
    scenario = load_scenario(scaled)
    out = {"study": "synthetic scheduling simulation; illustrative GPU cost model",
           "seed_start": seed_start, "n_seeds": n_seeds, "load_scale": load_scale,
           "scenario": scenario_data, "policies": {}}
    for name in policies:
        runs = []
        for seed in range(seed_start, seed_start + n_seeds):
            requests = generate_trace(scenario, seed)
            runs.append({"seed": seed,
                         **summarize(simulate(requests, scenario, POLICIES[name]()), scenario)})
        out["policies"][name] = {
            "aggregate": {k: _mean_sd([r[k] for r in runs]) for k in AGGREGATED},
            "runs": runs,
        }
    return out


def print_table(result):
    cols = ("output_tokens_per_s", "e2e_p99", "slo_violation_rate",
            "jain_slo_attainment", "jain_served_fraction")
    print(f"{'policy':<10}" + "".join(f"{c:>24}" for c in cols))
    for name, data in result["policies"].items():
        cells = []
        for c in cols:
            stat = data["aggregate"][c]
            cells.append(f"{'n/a':>24}" if stat is None
                         else f"{stat['mean']:>15.3f} ± {stat['sd']:<6.3f}")
        print(f"{name:<10}" + "".join(cells))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", type=Path)
    parser.add_argument("--policies", nargs="+", choices=sorted(POLICIES),
                        default=list(POLICIES))
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--load-scale", type=float, default=1.0,
                        help="multiply every tenant's arrival rate")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    if args.load_scale <= 0:
        parser.error("--load-scale must be positive")
    result = run(json.loads(args.scenario.read_text()), args.policies, args.seed,
                 args.seeds, args.load_scale)
    print_table(result)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as f:   # never overwrite results
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
