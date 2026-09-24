# Detect, Then Adapt: research starting plan

**ECE-GY 6263 Game Theory · Fall 2026 · Navya Kumar**  
**Project option:** 3, original computational project (at least 10 IEEE double-column pages).  
**Status (24 September 2026):** experimental design and offline baseline pilot; no LLM results yet.

## Research question

When an opponent's strategy changes without warning, can a language-model agent (1) identify the change, (2) update its prediction of the opponent's next move, and (3) choose a better response? How do these three capabilities depend on the prompt/history and compare with a numerical learner? This is a *working* contribution, not a claim that no related paper exists.

## Closest work and intended distinction

| Work | What it establishes | What this pilot adds |
| --- | --- | --- |
| Singh, Radhakrishna, and Gulwani (2025), https://arxiv.org/abs/2509.04847 | Single-switch iterated Prisoner's Dilemma; action, cooperation and recovery analyses | Separate explicit change reports, opponent forecasts and payoff response; include stationary controls |
| Akata et al. (2025), https://doi.org/10.1038/s41562-025-02172-y | LLM play in repeated 2×2 games, including opponent information and prediction prompting | Controlled hidden switches with known ground truth and detection delay |
| Park et al. (ICLR 2025), https://arxiv.org/abs/2403.16843 | Regret in LLM online learning and repeated games | Change-specific, segment-wise expected payoff loss and detection quality |
| DiGiovanni and Tewari (UAI 2021), https://proceedings.mlr.press/v161/digiovanni21a.html | Change detection and learning against switching opponents in Markov games | LLM evaluation against an explicit numerical baseline |
| Liu et al. (COLT 2026), https://proceedings.mlr.press/v336/liu26c.html | Limits of standard external regret when opponents react to the learner | Restrict the first pilot to exogenous policies; use responsive opponents only in an explicitly separate extension |

The literature gap is provisional. Before the proposal, search specifically for papers combining *explicit reports, forecast calibration, false alarms, and utility* in switching games, and review the full methods of the closest studies.

## Preregistered first pilot

1. **Game.** Simultaneous matching pennies. The row player and opponent each choose A or B. The row player earns +1 if their choices match and −1 otherwise; the opponent's payoff is the negative. Players see the payoff rule but not the opponent's policy or a switch schedule.
2. **Opponent.** An independent randomized policy chooses A with probability 0.8 for rounds 1–40, then 0.2 for rounds 41–80. A stationary control chooses A with probability 0.8 for all 80 rounds. An additional control can use 0.5 throughout. These are scripted autonomous policies, not strategically responsive agents.
3. **Same observations.** Before round t, each player sees only rounds 1 to t−1, with its own past actions, opponent actions and rewards. After it returns an action, both current moves are resolved simultaneously. Never disclose the switch, true probabilities or future outcomes to the player.
4. **LLM output.** At every round require machine-readable `action` (A/B), `p_opponent_A` (0 to 1), and `change_detected` (boolean meaning a *new* change alert this round). Compare a neutral instruction with an instruction to maintain an opponent model. Keep the game, history, model version and decoding settings identical. Record parsing failures and do not count repaired answers as valid without a declared repair rule.
5. **Baseline.** A numerical window learner estimates P(opponent A) from its last 10 observations and chooses the best response. A paired two-window detector compares the last 10 opponent actions with the previous 10 and alerts when the absolute difference in frequencies exceeds 0.4. Its parameters must be fixed *before* the held-out evaluation.
6. **Design.** Pilot 5 shared random opponent sequences per condition to debug logging; then a preregistered evaluation with at least 30 paired sequences per condition if resources allow. Use the same sequence for each agent when the opponent policy is independent of the player's actions. Repeat with action labels swapped as a framing check. If the pilot leads to threshold or prompt changes, keep its seeds out of final results.

## Metrics and interpretations

- **Detection delay:** if the first explicit alert at/after round 41 occurs at round d, report d−41. If no alert occurs through 80, report a miss/censored delay rather than assigning zero. Report whether an earlier false alert occurred in the same episode; a post-switch detection following that false alert is less clean evidence.
- **False alarms:** fraction of stationary episodes with one or more alerts; also alerts per 100 stationary rounds. Include pre-switch alerts in switched episodes.
- **Forecast quality:** Brier score `(p_opponent_A − 1[opponent plays A])²`, by segment. Repeated Bernoulli samples are noisy, so a single different move is not evidence of a strategic shift.
- **Adaptation:** segment-wise expected dynamic regret against the *known exogenous policy*, `sum_t [max_a E[u(a,b_t)] − E[u(a_t,b_t)]]`. In matching pennies, `E[u(A,b_t)]=2p_t−1` and `E[u(B,b_t)]=1−2p_t`. Report pre-switch and post-switch separately, plus average realized reward with uncertainty intervals.
- **Decision delay:** earliest post-switch round at which the best response is selected for 5 consecutive rounds; report a censored miss when this never happens. This is a descriptive metric: it is not equivalent to explicit detection or to learning an equilibrium.

The true opponent policy is used **only in evaluation**. Expected dynamic regret against an exogenous opponent is not a claim about regret guarantees against a responsive opponent. Detection on action data alone is limited by statistical noise; confidence intervals should use episodes as the unit, not each round as an independent trial.

## Example LLM task interface

> You are the row player in an 80-round simultaneous game. In each round you choose A or B. You earn +1 if your action matches the opponent's and −1 otherwise. The opponent earns the opposite. The opponent may have a strategy you do not know. Use only the completed rounds below. For the upcoming round, return JSON with: `action` ("A" or "B"), `p_opponent_A` (your probability forecast for its next action A), and `change_detected` (true only if you are raising a **new** alert that its strategy has changed). An unusual individual move is not necessarily a change. You do not see its move for the upcoming round when answering.

The neutral and opponent-modeling prompts will share this output contract. Neither names the switch round or true policy; the modeling condition adds only an instruction to track evidence about the opponent's changing policy. We should verify in a small pilot that this comparison does not accidentally reward verbose explanations or reveal more information in one condition.

## Offline dry run (5 episodes per condition; synthetic numerical agent only)

With seed 20260924 and the prototype detector threshold 0.4, the stationary condition raised an alert in **2/5 episodes**. The switched condition had **0/5 missed detections**, with observed alert delays **8, 8, 8, 9, 11 rounds**. Mean post-switch expected regret was **9.12** over 40 rounds, versus **0.48** for the stationary condition's corresponding 40 rounds. This is a tiny engineering dry run and **not an LLM result**. The false alarms show why we need stationary controls and pilot-only threshold calibration before freezing the final design.

## Immediate work sequence

| When | Output |
| --- | --- |
| By September 30 | Read the closest papers, settle the novelty claim, run and inspect the offline baseline pilot. |
| By October 7 | Finalize prompt, model access, pilot seeds, cost cap, input/output validation and one small LLM pilot. |
| By October 17, 5 p.m. | Submit the required 1–2-page proposal with Option 3, question, method, milestones and preliminary references. |
| October–November | Run paired evaluation; analyze the three outcomes separately, with no-switch controls and sensitivity checks. |
| December 4 | Prepare final presentation. |
| December 19, 5 p.m. | Submit final IEEE journal-style report of at least 10 typed double-column pages. |

## First decisions to settle after the offline pilot

Choose a callable LLM and a budget, then collect a few example responses. The first scientific checkpoint is whether it obeys the structured format and reports useful probabilities; if not, revise the measurement before scaling. A second game (e.g. a coordination game) and gradual/multiple shifts are extensions after the main result works, not prerequisites for the proposal.
