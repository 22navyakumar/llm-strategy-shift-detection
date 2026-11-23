# Phase 2: LLM pilot and instrumentation

**Status:** In progress  
**Started:** September 25, 2026

## Objective

Confirm that a selected LLM can follow the task contract and produce auditable
pilot data before freezing and scaling the formal evaluation.

## Already available

- [x] Structured output with `action`, `p_opponent_A`, and `change_detected`.
- [x] Server-side JSON schema plus local response validation.
- [x] Neutral and opponent-modeling prompt conditions.
- [x] Per-run seed, condition, prompt version, and log-schema metadata.
- [x] Provider response ID, returned model, latency, and token-usage logging.
- [x] API and parsing-error records without silent baseline substitution.
- [x] Exclusive output creation to prevent accidental result overwrites.
- [x] Complete 80-round offline mock validation.

## Work plan

### A. Freeze the pilot configuration

- [x] Select local `qwen3.5:9b-q4_K_M` as the exact pilot model identifier.
- [x] Set the Phase 2 inference budget to **$0** by using local Ollama.
- [x] Pin and record the OpenAI SDK at `openai==3.19.2`.
- [x] Set deterministic pilot generation: temperature 0, seed 20261101,
  16,384-token context, 128-token output limit, and thinking disabled.
- [ ] Freeze the neutral and opponent-modeling prompt text.
- [x] Start Phase 2 pilot seeds at `20261101`; Phase 3 must use a disjoint set.

### B. Complete experiment infrastructure

- [ ] Add a paired multi-episode runner and run manifest.
- [ ] Add the stationary `P(A)=0.5` control.
- [ ] Add action-label swapping as a framing check.
- [ ] Record the Git commit and environment/package versions with each run.
- [ ] Add explicit completed, partial, failed, and invalid episode status.
- [ ] Test API error, incomplete response, refusal, and parse-failure paths.

### C. Run the small LLM pilot

- [ ] Begin with 3–5 calls to verify format and estimate cost.
- [ ] Inspect forecasts, alerts, action choices, latency, and token usage.
- [ ] Run a small number of complete episodes only after the smoke test passes.
- [ ] Run both prompt conditions on paired opponent sequences.
- [ ] Inspect stationary behavior for false alerts.
- [ ] Document every prompt or protocol change prompted by the pilot.

### D. Prepare the Phase 3 freeze

- [ ] Define the final sample size and episode-level uncertainty intervals.
- [ ] Freeze prompts, model, SDK, settings, conditions, seeds, and analysis code.
- [ ] Verify pilot seeds are excluded from final evaluation seeds.
- [ ] Create a frozen protocol/version tag.
- [ ] Estimate and approve the full Phase 3 cost.

## Pilot acceptance checks

Phase 2 is complete only when:

- [ ] Structured-output compliance is adequate under the declared failure rule.
- [ ] Logs are sufficient to reconstruct and audit every call.
- [ ] Paired runs and all planned controls execute offline and with the model.
- [ ] No prompt condition reveals the switch schedule or true probabilities.
- [ ] Failure handling never silently changes the assigned agent or condition.
- [ ] Cost and latency are acceptable for the planned sample size.
- [ ] The complete Phase 3 protocol is frozen before final data collection.

## Decision log

Record Phase 2 decisions here as they are made.

| Date | Decision | Rationale | Evidence |
| --- | --- | --- | --- |
| 2026-09-25 | Track phase work in `docs/phases/`. | Keep project management next to the research plan and under version control. | This tracker |
| 2026-09-25 | Use `gpt-5.6-terra` with a $5 Phase 2 cap. | Balance capability and cost for the first real-model pilot. | [`config/phase2_pilot.json`](../../config/phase2_pilot.json) |
| 2026-09-25 | Use low effort with current-turn reasoning context. | Make the setting explicit and prevent unlogged cross-call reasoning state while manually supplying full history. | [`config/phase2_pilot.json`](../../config/phase2_pilot.json) |
| 2026-09-25 | Supersede the paid OpenAI pilot with local `qwen3.5:9b-q4_K_M`. | Run Phase 2 with no inference charge while retaining a capable 9B model that fits the 16 GB M4 system. | [`config/phase2_pilot.json`](../../config/phase2_pilot.json) |
