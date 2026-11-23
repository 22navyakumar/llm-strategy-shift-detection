# Phase 1: Experimental foundation

**Status:** Complete  
**Completed:** September 24, 2026

## Objective

Define a defensible experiment and establish a reproducible numerical baseline
before making claims about LLM behavior.

## Completed work

- [x] Defined an 80-round simultaneous matching-pennies experiment.
- [x] Defined the switched opponent as `P(A)=0.8` for rounds 1–40 and
  `P(A)=0.2` for rounds 41–80.
- [x] Defined a stationary `P(A)=0.8` control.
- [x] Separated explicit change detection, next-action forecasting, and
  adaptation into distinct outcomes.
- [x] Implemented a 10-round window learner and paired-window detector.
- [x] Calibrated candidate thresholds on pilot-only seeds.
- [x] Selected and froze the baseline threshold at `0.6`, with an alert when
  the frequency difference strictly exceeds `0.6`.
- [x] Replaced the floating-point threshold comparison with exact action-count
  arithmetic.
- [x] Corrected detection timing so a round-41 alert is treated as a false
  alarm; round 42 is the earliest evidence-based detection.
- [x] Evaluated the numerical baseline on 30 held-out seeds per condition.
- [x] Added an offline mock run and validation checks.

## Baseline findings

On the held-out evaluation:

- Stationary false-alert episodes: **0/30**
- Switched episodes detected: **21/30**
- Switched episodes missed: **9/30**
- Mean detection delay among detected episodes: **9.24 rounds**
- Mean post-switch expected dynamic regret: **7.24**
- Mean expected regret in the corresponding stationary segment: **0.24**

These are scripted numerical-baseline results, not LLM findings.

## Evidence

- [Research plan](../research_plan.md)
- [Baseline implementation](../../switching_game_pilot.py)
- [Calibration program](../../calibrate_baseline.py)
- [Held-out baseline results](../../results/baseline_results.json)
- [LLM/mock pilot runner](../../run_llm_pilot.py)

## Phase 1 exit criteria

- [x] Experiment and observability rules are explicit.
- [x] Baseline parameters are calibrated without using held-out seeds.
- [x] Held-out baseline results are reproducible.
- [x] Known threshold and causal-timing errors are corrected.
- [x] Phase 1 changes are committed and pushed (`bb91b59`).

