# Phase 1: Simulator and conventional baselines

**Status:** Complete, pending review  
**Started / completed:** November 22, 2026

## Objective

Build a reproducible scheduling-level simulator of shared LLM inference and
the four conventional baseline policies, so the bargaining policy can be
dropped in and compared on identical traces.

## Completed work

- [x] Tenant model: Poisson or on/off (bursty) arrivals with the long-run rate
  preserved; lognormal prompt and output lengths; declared `max_output`;
  end-to-end latency SLO; weight; priority class. ([`workload.py`](../../llmsched/workload.py))
- [x] Matched traces: each tenant has its own RNG stream seeded by
  (seed, tenant), so all policies see identical requests, and changing one
  tenant's parameters (e.g. misreporting later) does not perturb others.
- [x] Iteration-level continuous-batching simulator with a batch-size limit,
  a per-iteration prefill-token budget, and KV-cache admission by reservation
  of `prompt + max_output` tokens (no preemption). ([`simulator.py`](../../llmsched/simulator.py))
- [x] Baselines ([`policies.py`](../../llmsched/policies.py)): FCFS; static
  priority; weighted fair sharing (Virtual Token Counter, Sheng et al. 2024);
  weighted DRF over batch slots and KV cache (Ghodsi et al. 2011).
- [x] Metrics ([`metrics.py`](../../llmsched/metrics.py)): output tokens/s,
  p50/p95/p99 end-to-end latency and TTFT, SLO violation rate (unfinished and
  rejected requests count as violations), per-tenant service, Jain's index,
  scheduler overhead per iteration.
- [x] Multi-seed runner with mean ± SD aggregation and no-overwrite output
  ([`run_experiment.py`](../../run_experiment.py)).
- [x] 16 unit tests covering determinism, roofline cost derivation and timing, KV capacity,
  rejection without deadlock, priority order, WFQ weighted shares and idle
  credit, DRF selection, and metric definitions. ([`tests/`](../../tests/test_simulator.py))

## Modeling decisions

| Decision | Rationale |
| --- | --- |
| Policies choose *which tenant* to admit next; FCFS within a tenant. | Keeps every policy on the same admission mechanism so differences are due to the allocation rule. |
| Blocking admission: if the chosen head request does not fit, admission stops for that iteration. | Prevents large requests from being starved by smaller ones; applies identically to all policies. |
| Reserve `prompt + max_output` KV tokens on admission. | Uses only information a real server has (declared `max_tokens`); avoids modeling preemption. Over-declaring `max_output` is a natural misreporting lever for Phase 3. |
| Roofline cost model: iteration time = max(memory time, compute time). | Derived in [`hardware.py`](../../llmsched/hardware.py) from Llama-2-7B architecture, the A100-80GB datasheet, and PagedAttention's KV accounting, so every constant is traceable. |
| Count service only up to the arrival horizon, including tokens of unfinished requests. | After the horizon every backlog drains, which would hide unequal service. |
| Nominal load = 90% of FCFS saturation throughput. | Saturation is policy-dependent (below), so the operating point is defined against the simplest policy and stated explicitly. |

## GPU cost model (A100-80GB, Llama-2-7B FP16)

| Quantity | Value | Source |
| --- | --- | --- |
| KV cache per token | 2 × 32 layers × 4096 × 2 B = 0.5 MiB | Model architecture; PagedAttention accounting |
| KV capacity | 111,618 tokens | (0.9 × 80 GB − 13.48 GB weights) / 0.5 MiB; vLLM default 90% memory |
| Weight read per iteration | 8.26 ms | 13.48 GB / (0.8 × 2,039 GB/s) |
| Attention read per resident KV token | 0.32 µs | 0.5 MiB / (0.8 × 2,039 GB/s) |
| Compute per processed token | 86.4 µs | 2 × 6.74e9 FLOPs / (0.5 × 312 TFLOPS) |
| Max batch | 256 sequences | vLLM default `max_num_seqs` |
| Prefill budget per iteration | 4096 tokens | Assumption |

The 80% bandwidth and 50% FLOP utilization figures are assumptions and are
the first parameters for a sensitivity check (`"gpu": {"roofline": {...}}`
in a scenario file).

## Saturation throughput is policy-dependent

Under heavy overload (3× an earlier rate setting, 3 seeds), tokens served per
second during the arrival window were about **850 for FCFS, 1,010 for weighted
fair sharing, 1,310 for DRF and 1,370 for static priority**. Policies that
favor small-reservation `chat` requests fit more sequences into the KV cache,
so the throughput–fairness trade-off appears even among the baselines.

## Baseline results (synthetic, 10 seeds from 20261122)

**Nominal load (1.0×, ~765 tok/s offered)**, [`results/phase1_mixed_3tenant_load1.0.json`](../../results/phase1_mixed_3tenant_load1.0.json):

| Policy | Output tok/s | p99 e2e (s) | SLO violation rate | Jain (SLO attainment) | SLO attainment chat / code / batch |
| --- | --- | --- | --- | --- | --- |
| FCFS | 702 ± 82 | 60.4 ± 21.4 | 0.346 ± 0.170 | 0.879 | 0.57 / 0.55 / 1.00 |
| Static priority | 705 ± 84 | 63.7 ± 25.6 | 0.122 ± 0.054 | 0.982 | 0.90 / 0.74 / 0.99 |
| Weighted fair (VTC) | 705 ± 84 | 63.2 ± 24.1 | 0.166 ± 0.084 | 0.951 | 0.89 / 0.62 / 0.99 |
| DRF | 706 ± 84 | 61.9 ± 25.3 | 0.154 ± 0.074 | 0.952 | 0.90 / 0.62 / 0.99 |

**Overload (1.5×)**, [`results/phase1_mixed_3tenant_load1.5.json`](../../results/phase1_mixed_3tenant_load1.5.json):

| Policy | SLO violation rate | Jain (SLO attainment) | Jain (served fraction) | Jain (weighted service) | Served fraction chat / code / batch |
| --- | --- | --- | --- | --- | --- |
| FCFS | 0.715 ± 0.141 | 0.613 | 0.996 | 0.945 | 0.69 / 0.66 / 0.66 |
| Static priority | 0.337 ± 0.123 | 0.835 | 0.926 | 0.930 | 0.98 / 0.92 / 0.52 |
| Weighted fair (VTC) | 0.363 ± 0.121 | 0.811 | 0.946 | 0.975 | 0.98 / 0.76 / 0.61 |
| DRF | 0.362 ± 0.128 | 0.797 | 0.945 | 0.966 | 0.98 / 0.82 / 0.57 |

Interpretation: the fairness notions disagree. FCFS spreads the shortfall
evenly (served-fraction Jain ≈ 1) but misses most SLOs; weighted fair sharing
best equalizes weighted token service, as designed; priority meets the most
SLOs by starving `batch`. A bargaining policy with explicit utilities and
disagreement points is a principled way to choose among these. The bursty
`code` tenant is the hardest to serve under every policy. Scheduler overhead
is under 1 µs per iteration for all baselines.

## Known limitations

- [x] ~~Weighted-service Jain is demand-driven below saturation~~ — service is
  now counted within the horizon, a served-fraction index was added, and an
  overload run discriminates the policies.
- [x] ~~Cost constants were placeholders~~ — replaced by the roofline
  derivation above.
- [ ] Sensitivity of results to the bandwidth/FLOP utilization assumptions
  (Phase 3).
- [ ] Roofline ignores kernel-launch overhead and the quadratic attention
  term in long prefills; adequate for prompts ≤ 8k tokens.
- [ ] Single GPU, no preemption; multi-GPU is out of scope unless time permits.

## Exit criteria

- [x] All four baselines run on matched traces and pass 16 unit tests.
- [x] Results reproduce from a single command per load level.
- [x] Cost model constants are sourced.
- [ ] Reviewed by Navya and committed.
