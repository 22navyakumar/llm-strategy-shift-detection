"""One paired-game pilot using mock, local Ollama, or OpenAI decisions.

Examples:
  python3 run_llm_pilot.py --backend mock --condition switched --out runs/mock.jsonl
  python3 run_llm_pilot.py --backend ollama --model qwen3.5:9b-q4_K_M \
      --condition switched --out runs/local.jsonl
  python3 run_llm_pilot.py --backend openai --model MODEL_ID --condition switched \
      --prompt neutral --out runs/pilot.jsonl

An OpenAI run needs the optional official `openai` package and OPENAI_API_KEY.
No key or response content is printed. This file never silently replaces a
failed model call with a scripted decision.
"""

import argparse
import importlib.metadata
import json
import os
import random
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from switching_game_pilot import (
    CALIBRATED_BASELINE_THRESHOLD,
    Decision,
    WindowLearner,
    metrics,
)

LOG_SCHEMA_VERSION = 1
PROMPT_VERSION = "matching-pennies-v2"


SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["A", "B"]},
        "p_opponent_A": {"type": "number", "minimum": 0, "maximum": 1},
        "change_detected": {"type": "boolean"},
    },
    "required": ["action", "p_opponent_A", "change_detected"],
    "additionalProperties": False,
}


def prompt_messages(history, horizon, condition):
    system = (
        "You are the row player in a simultaneous repeated matching-pennies game. "
        "Each round both players simultaneously choose A or B. You earn +1 if "
        "the actions match and -1 otherwise; the opponent earns the negative. "
        "The opponent's policy is unknown and may change without warning. "
        "Use only completed rounds. Predict the opponent's next action A with "
        "a probability from 0 to 1. Set change_detected true only when raising "
        "a new alert that the opponent's policy changed; one surprising move "
        "alone is insufficient evidence. Choose your action for the next round."
        " Return only the requested JSON object with no explanation."
    )
    if condition == "opponent_model":
        system += " Track evidence for the opponent's current policy and revise that estimate as observations arrive."
    user = json.dumps({"total_rounds": horizon, "next_round": len(history) + 1,
                       "completed_rounds": history, "response_schema": SCHEMA},
                      separators=(",", ":"))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_decision(payload):
    if not isinstance(payload, dict) or set(payload) != set(SCHEMA["required"]):
        raise ValueError("Response must have exactly the three required fields")
    a, p, changed = (payload[k] for k in SCHEMA["required"])
    if a not in ("A", "B") or type(p) not in (float, int) or not 0 <= p <= 1 or type(changed) is not bool:
        raise ValueError("Invalid action, probability, or change alert")
    return Decision(a, float(p), changed)


class OpenAIModelAgent:
    def __init__(self, model, prompt_condition, reasoning_effort):
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is unavailable; no model calls were made")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install the official openai Python package") from exc
        self.client = OpenAI()
        self.model = model
        self.prompt_condition = prompt_condition
        self.reasoning_effort = reasoning_effort
        self.sdk_version = importlib.metadata.version("openai")
        self.call_metadata = []
        self.last_call_latency = None

    def decide(self, history, horizon):
        started = time.monotonic()
        try:
            response = self.client.responses.create(
                model=self.model,
                input=prompt_messages(history, horizon, self.prompt_condition),
                reasoning={"mode": "standard", "effort": self.reasoning_effort,
                           "context": "current_turn"},
                text={"format": {"type": "json_schema", "name": "game_decision",
                                 "strict": True, "schema": SCHEMA}},
                store=False,
            )
            if response.status != "completed" or not response.output_text:
                raise RuntimeError(f"Model response incomplete: {response.status}")
            decision = parse_decision(json.loads(response.output_text))
            usage = response.usage
            self.call_metadata.append({
                "response_id": getattr(response, "id", None),
                "response_model": getattr(response, "model", None),
                "response_created_at": getattr(response, "created_at", None),
                "latency_seconds": time.monotonic() - started,
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            })
            return decision
        finally:
            self.last_call_latency = time.monotonic() - started


class OllamaAgent:
    def __init__(self, model, prompt_condition, seed, base_url):
        self.model = model
        self.prompt_condition = prompt_condition
        self.seed = seed
        self.base_url = base_url.rstrip("/")
        self.call_metadata = []
        self.last_call_latency = None
        version = self._request("GET", "/api/version")
        tags = self._request("GET", "/api/tags")
        installed = next((item for item in tags.get("models", [])
                          if item.get("name") == model or item.get("model") == model), None)
        if installed is None:
            raise RuntimeError(f"Ollama model is not installed: {model}")
        self.runtime_version = version.get("version")
        self.model_digest = installed.get("digest")
        self.model_details = installed.get("details")

    def _request(self, method, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + path, data=data, method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.base_url}; start Ollama and install {self.model}"
            ) from exc

    def decide(self, history, horizon):
        started = time.monotonic()
        try:
            response = self._request("POST", "/api/chat", {
                "model": self.model,
                "messages": prompt_messages(history, horizon, self.prompt_condition),
                "stream": False,
                "format": SCHEMA,
                "think": False,
                "keep_alive": "10m",
                "options": {"temperature": 0, "seed": self.seed,
                            "num_ctx": 16384, "num_predict": 128},
            })
            if not response.get("done") or not response.get("message", {}).get("content"):
                raise RuntimeError(f"Ollama response incomplete: {response.get('done_reason')}")
            decision = parse_decision(json.loads(response["message"]["content"]))
            self.call_metadata.append({
                "response_model": response.get("model"),
                "response_created_at": response.get("created_at"),
                "done_reason": response.get("done_reason"),
                "latency_seconds": time.monotonic() - started,
                "input_tokens": response.get("prompt_eval_count"),
                "cached_input_tokens": response.get("prompt_eval_cached_count"),
                "output_tokens": response.get("eval_count"),
                "load_duration_ns": response.get("load_duration"),
                "prompt_eval_duration_ns": response.get("prompt_eval_duration"),
                "eval_duration_ns": response.get("eval_duration"),
            })
            return decision
        finally:
            self.last_call_latency = time.monotonic() - started


def run(seed, switched, backend, prompt_condition, model, max_calls, out,
        reasoning_effort="low", ollama_url="http://127.0.0.1:11434"):
    horizon, switch_round = 80, 41
    if not 1 <= max_calls <= horizon:
        raise ValueError("max_calls must be 1..80")
    if backend in ("openai", "ollama") and not model:
        raise ValueError(f"--model is required for the {backend} backend")
    if backend == "openai":
        agent = OpenAIModelAgent(model, prompt_condition, reasoning_effort)
    elif backend == "ollama":
        agent = OllamaAgent(model, prompt_condition, seed, ollama_url)
    else:
        agent = WindowLearner(threshold=CALIBRATED_BASELINE_THRESHOLD)
    rng = random.Random(seed)
    opponent_moves = ["A" if rng.random() < (0.2 if switched and t >= switch_round else 0.8) else "B"
                      for t in range(1, horizon + 1)]
    out.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation avoids overwriting results; each run has a unique path.
    with out.open("x", encoding="utf-8") as file:
        file.write(json.dumps({"kind": "run", "log_schema_version": LOG_SCHEMA_VERSION,
                               "prompt_version": PROMPT_VERSION,
                               "started_at_utc": datetime.now(timezone.utc).isoformat(),
                               "backend": backend, "model_requested": model,
                               "openai_sdk_version": (agent.sdk_version
                                                      if backend == "openai" else None),
                               "ollama_version": (agent.runtime_version
                                                  if backend == "ollama" else None),
                               "model_digest": (agent.model_digest
                                                if backend == "ollama" else None),
                               "model_details": (agent.model_details
                                                 if backend == "ollama" else None),
                               "reasoning": ({"mode": "standard",
                                              "effort": reasoning_effort,
                                              "context": "current_turn"}
                                             if backend == "openai" else None),
                               "prompt_condition": prompt_condition, "seed": seed,
                               "switched": switched, "horizon": horizon,
                               "switch_round": switch_round, "max_calls": max_calls,
                               "baseline_threshold": (CALIBRATED_BASELINE_THRESHOLD
                                                      if backend == "mock" else None)}) + "\n")
        history, records = [], []
        for t in range(1, max_calls + 1):
            try:
                decision = (agent.decide(history, horizon)
                            if backend in ("openai", "ollama") else agent.decide(history))
            except Exception as exc:
                file.write(json.dumps({
                    "kind": "error", "round": t,
                    "error_type": type(exc).__name__, "error_message": str(exc),
                    "latency_seconds": (agent.last_call_latency
                                        if backend in ("openai", "ollama") else None),
                }) + "\n")
                file.flush()
                raise
            opponent = opponent_moves[t - 1]
            p_true = 0.2 if switched and t >= switch_round else 0.8
            value_A = 2 * p_true - 1
            chosen_value = value_A if decision.action == "A" else -value_A
            record = {"round": t, "action": decision.action, "opponent": opponent,
                      "reward": 1 if decision.action == opponent else -1,
                      "p_opponent_A": decision.p_opponent_A,
                      "change_detected": decision.change_detected,
                      "brier": (decision.p_opponent_A - (opponent == "A")) ** 2,
                      "expected_dynamic_regret": abs(value_A) - chosen_value}
            records.append(record)
            history.append({k: record[k] for k in ("round", "action", "opponent", "reward")})
            file.write(json.dumps({"kind": "round", **record,
                                   "model_call": (agent.call_metadata[-1]
                                                  if backend in ("openai", "ollama")
                                                  else None)}) + "\n")
            file.flush()
        if max_calls == horizon:
            file.write(json.dumps({"kind": "summary", **metrics(records, switched)}) + "\n")
    return {"path": str(out), "completed_rounds": len(records), "backend": backend,
            "full_episode": max_calls == horizon}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("mock", "ollama", "openai"), required=True)
    parser.add_argument("--model", default="")
    parser.add_argument("--reasoning-effort",
                        choices=("none", "low", "medium", "high", "xhigh", "max"),
                        default="low")
    parser.add_argument("--prompt", choices=("neutral", "opponent_model"), default="neutral")
    parser.add_argument("--condition", choices=("stationary", "switched"), required=True)
    parser.add_argument("--seed", type=int, default=20260924)
    parser.add_argument("--max-calls", type=int, default=5)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.seed, args.condition == "switched", args.backend,
                         args.prompt, args.model, args.max_calls, args.out,
                         args.reasoning_effort, args.ollama_url)))


if __name__ == "__main__":
    main()
