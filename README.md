# Game-theoretic resource allocation for multi-tenant LLM inference

Research project for NYU ECE-GY 6263 Game Theory (Fall 2026, Option 3). We
simulate tenants with heterogeneous latency and throughput needs sharing GPU
inference capacity, and compare a weighted Nash-bargaining (weighted
proportional-fairness) scheduler with conventional baselines, including under
strategic misreporting. See the [proposal summary and feedback](docs/proposal.md).

## Status

- [x] Phase 1: simulator, workload model, and FCFS / static priority / weighted
  fair sharing / DRF baselines — [tracker](docs/phases/phase-1.md)
- [x] Phase 2: weighted Nash-bargaining scheduler — [tracker](docs/phases/phase-2.md),
  [formulation](docs/formulation.md)
- [ ] Phase 3: load, robustness, and misreporting experiments — [tracker](docs/phases/phase-3.md)
- [ ] Phase 4: presentation (Dec 4) and IEEE report (Dec 19) — [tracker](docs/phases/phase-4.md)

## Run

Python 3.10+, standard library only.

```bash
python3 -m unittest discover -s tests
python3 run_experiment.py config/scenarios/mixed_3tenant.json --seeds 10
python3 run_experiment.py config/scenarios/mixed_3tenant.json --seeds 10 --load-scale 1.5
```

`--out PATH` saves full per-seed results as JSON and refuses to overwrite an
existing file.

## Layout

| Path | Contents |
| --- | --- |
| `llmsched/workload.py` | Tenant specs, bursty arrivals, seeded matched traces |
| `llmsched/hardware.py` | Roofline derivation of GPU cost constants (A100-80GB, Llama-2-7B) |
| `llmsched/simulator.py` | Iteration-level continuous-batching GPU simulator with KV-cache admission |
| `llmsched/policies.py` | Baseline admission policies and the static partition (disagreement point) |
| `llmsched/bargaining.py` | Nash-bargaining solver and scheduling policy |
| `llmsched/registry.py` | All runnable policies by name |
| `llmsched/metrics.py` | Throughput, latency percentiles, SLO attainment, Jain's index |
| `config/scenarios/` | Scenario definitions |
| `results/` | Saved experiment outputs |
| `archive/strategy_shift/` | Earlier, unrelated strategy-shift detection project, kept for reference |

## Important limits

GPU costs come from an analytical roofline model of published hardware and
model specifications, with assumed 80% bandwidth and 50% FLOP utilization;
they are estimates, not measurements. All results are synthetic simulator
outputs and describe a scheduling-level model, not a production inference
engine.
