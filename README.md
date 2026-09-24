# LLM strategy-shift detection

Research project for NYU ECE-GY 6263 Game Theory (Fall 2026). The working question is whether an LLM playing a repeated game can **report an opponent strategy change**, **forecast the opponent's next action**, and **improve its response**. These are distinct measurements. We do not yet claim novelty or report LLM findings.

## Status

- [x] Preliminary literature map and experimental protocol: [`docs/research_plan.md`](docs/research_plan.md)
- [x] Synthetic matching-pennies environment and window-learning baseline: [`switching_game_pilot.py`](switching_game_pilot.py)
- [x] Pilot-only threshold calibration and held-out numerical evaluation: [`calibrate_baseline.py`](calibrate_baseline.py), [`results/baseline_results.json`](results/baseline_results.json)
- [x] Add a structured-output model pilot runner with an offline mock validation: [`run_llm_pilot.py`](run_llm_pilot.py)
- [ ] Connect a model account; freeze prompts, model version, seeds, and decoding settings
- [ ] Run paired LLM episodes and analysis with stationary controls
- [ ] Submit Option 3 proposal by October 17, 2026, 5 p.m.

## Run the offline experiment

Python 3.10+; no third-party packages required:

```bash
python3 switching_game_pilot.py --episodes 5
python3 calibrate_baseline.py > baseline_results.json
python3 run_llm_pilot.py --backend mock --condition switched --max-calls 80 --out runs/mock_switched.jsonl
```

The numerical opponent uses a fixed independent policy with `P(A)=0.8` for rounds 1–40 and `P(A)=0.2` for rounds 41–80. Stationary controls keep `P(A)=0.8`. The player sees prior opponent actions only; the evaluator knows the hidden policy for expected dynamic-regret scoring. Paired seeds reuse the same opponent sequence across learner variants. The game is simultaneous, so an agent cannot see the current opponent move before choosing.

## Important limits

The baseline detector threshold is calibrated at `0.6` (an alert occurs when the window-frequency difference strictly exceeds `0.6`). It was selected on synthetic pilot data; the held-out numbers describe a **scripted learner**, not an LLM. An LLM runner requires model access and a specified cost limit. Do not commit credentials, raw private prompts, or any personal data. The planned prompt contract and literature distinction are in the research plan.

For an actual model pilot, install the official `openai` Python package, configure `OPENAI_API_KEY` outside the repository, choose a model ID, and run `python3 run_llm_pilot.py --backend openai --model MODEL_ID --condition switched --prompt neutral --max-calls 5 --out runs/pilot.jsonl`. The default is limited to five calls; explicitly set 80 only after checking prompt quality, token use and costs. ChatGPT subscription access does not by itself establish API access. The `runs/` directory is ignored by Git until results have been reviewed.
