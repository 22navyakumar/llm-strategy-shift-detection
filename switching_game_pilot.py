"""Reproducible *offline* pilot; no LLM is called.

Run: python3 switching_game_pilot.py --episodes 5
The JSON summary is synthetic baseline evidence, not an LLM research result.
"""
import argparse
import json
import random
from dataclasses import dataclass

CALIBRATED_BASELINE_THRESHOLD = 0.6


@dataclass(frozen=True)
class Decision:
    action: str
    p_opponent_A: float
    change_detected: bool


class WindowLearner:
    def __init__(self, width=10, threshold=CALIBRATED_BASELINE_THRESHOLD):
        self.width = width
        self.threshold = threshold

    def decide(self, history):
        observations = [r["opponent"] for r in history]
        last = observations[-self.width:]
        p = (last.count("A") + 1) / (len(last) + 2)  # Beta(1,1) estimate
        alert = False
        if len(observations) >= 2 * self.width:
            before = observations[-2*self.width:-self.width]
            # Compare integer counts so the calibrated boundary is not changed by
            # floating-point subtraction (for example, 0.8 - 0.2 > 0.6).
            alert = abs(last.count("A") - before.count("A")) > self.threshold * self.width
        # Only newly crossing the threshold counts as a new alert.
        previous = getattr(self, "previous_alert_state", False)
        self.previous_alert_state = alert
        return Decision("A" if p >= 0.5 else "B", p, alert and not previous)


def episode(seed, switched, agent=None, length=80, switch_round=41):
    rng = random.Random(seed)
    opponent_moves = ["A" if rng.random() < (0.2 if switched and t >= switch_round else 0.8) else "B"
                      for t in range(1, length+1)]
    player = agent if agent is not None else WindowLearner()
    history, records = [], []
    for t, opponent in enumerate(opponent_moves, start=1):
        decision = player.decide(history)
        if decision.action not in ("A", "B") or not 0 <= decision.p_opponent_A <= 1:
            raise ValueError("Invalid decision")
        probability = 0.2 if switched and t >= switch_round else 0.8
        value_A, value_B = 2 * probability - 1, 1 - 2 * probability
        selected_value = value_A if decision.action == "A" else value_B
        record = {"round": t, "action": decision.action, "opponent": opponent,
                  "reward": 1 if decision.action == opponent else -1,
                  "p_opponent_A": decision.p_opponent_A,
                  "change_detected": decision.change_detected,
                  "brier": (decision.p_opponent_A - (opponent == "A"))**2,
                  "expected_dynamic_regret": max(value_A, value_B) - selected_value}
        records.append(record)
        history.append({k: record[k] for k in ("round", "action", "opponent", "reward")})
    return records


def metrics(records, switched, switch_round=41):
    alerts = [r["round"] for r in records if r["change_detected"]]
    # A round-t decision sees data only through t-1. The first alert that can
    # contain evidence from a round-41 switch is therefore on round 42.
    first_post = next((t for t in alerts if t > switch_round), None) if switched else None
    post = [r for r in records if r["round"] >= switch_round]
    pre = [r for r in records if r["round"] < switch_round]
    response = None
    if switched:
        response = next((post[i]["round"] - switch_round for i in range(len(post)-4)
                         if all(r["action"] == "B" for r in post[i:i+5])), None)
    return {"detection_delay": None if first_post is None else first_post-switch_round,
            "detection_missed": bool(switched and first_post is None),
            "false_alarm": bool([t for t in alerts if t <= switch_round] if switched else alerts),
            "alerts": len(alerts), "response_delay": response,
            "pre_regret": sum(r["expected_dynamic_regret"] for r in pre),
            "post_regret": sum(r["expected_dynamic_regret"] for r in post),
            "pre_brier": sum(r["brier"] for r in pre)/len(pre),
            "post_brier": sum(r["brier"] for r in post)/len(post),
            "mean_reward": sum(r["reward"] for r in records)/len(records)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260924)
    parser.add_argument("--threshold", type=float, default=CALIBRATED_BASELINE_THRESHOLD)
    parser.add_argument("--trajectories", type=str, default="")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be in [0, 1]")
    summary = {"study": "offline numerical baseline only", "seed": args.seed,
               "threshold": args.threshold, "episodes_per_condition": args.episodes}
    trajectories = []
    for switched in (False, True):
        results = []
        for i in range(args.episodes):
            records = episode(args.seed+i, switched, agent=WindowLearner(threshold=args.threshold))
            results.append(metrics(records, switched))
            if args.trajectories:
                trajectories.append({"switched": switched, "seed": args.seed+i, "rounds": records})
        summary["switched" if switched else "stationary"] = {
            "mean_post_regret": sum(r["post_regret"] for r in results)/len(results),
            "mean_post_brier": sum(r["post_brier"] for r in results)/len(results),
            "false_alarm_episodes": sum(r["false_alarm"] for r in results),
            "detection_misses": sum(r["detection_missed"] for r in results),
            "detection_delays_observed": [r["detection_delay"] for r in results if r["detection_delay"] is not None],
            "response_delays_observed": [r["response_delay"] for r in results if r["response_delay"] is not None]}
    if args.trajectories:
        with open(args.trajectories, "w", encoding="utf8") as out:
            json.dump(trajectories, out, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
