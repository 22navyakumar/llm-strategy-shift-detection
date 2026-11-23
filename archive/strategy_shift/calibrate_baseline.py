"""Calibrate a scripted detector on pilot seeds and report held-out results.

Run: python3 calibrate_baseline.py > baseline_results.json
This experiment makes no LLM calls. Results are synthetic numerical controls.
"""
import json
from switching_game_pilot import WindowLearner, episode, metrics

THRESHOLDS = (0.4, 0.5, 0.6, 0.7)
PILOT_SEED = 20260924
EVALUATION_SEED = 20271024
PILOT_EPISODES = 100
EVALUATION_EPISODES = 30
MAX_FALSE_ALARM_RATE = 0.05


def evaluate(threshold, seed, n):
    by_condition = {}
    for switched in (False, True):
        rows = [metrics(episode(seed + i, switched, WindowLearner(threshold=threshold)), switched)
                for i in range(n)]
        delays = [row["detection_delay"] for row in rows if row["detection_delay"] is not None]
        by_condition["switched" if switched else "stationary"] = {
            "n": n,
            "false_alarm_episodes": sum(row["false_alarm"] for row in rows),
            "missed_detections": sum(row["detection_missed"] for row in rows),
            "detected_count": len(delays),
            "mean_detection_delay_if_detected": sum(delays) / len(delays) if delays else None,
            "mean_post_expected_dynamic_regret": sum(row["post_regret"] for row in rows) / n,
            "mean_post_brier": sum(row["post_brier"] for row in rows) / n,
            "mean_realized_reward": sum(row["mean_reward"] for row in rows) / n,
        }
    return by_condition


def main():
    pilot = {str(t): evaluate(t, PILOT_SEED, PILOT_EPISODES) for t in THRESHOLDS}
    eligible = [t for t in THRESHOLDS if pilot[str(t)]["stationary"]["false_alarm_episodes"]
                <= PILOT_EPISODES * MAX_FALSE_ALARM_RATE]
    if not eligible:
        selected = None
        holdout = None
    else:
        selected = min(eligible, key=lambda t: (
            pilot[str(t)]["switched"]["missed_detections"],
            pilot[str(t)]["switched"]["mean_detection_delay_if_detected"] or float("inf")))
        holdout = evaluate(selected, EVALUATION_SEED, EVALUATION_EPISODES)
    print(json.dumps({
        "study": "synthetic numerical baseline; no LLM calls",
        "rule": "lowest pilot misses, then detection delay, subject to <=5% stationary episode false alarms",
        "pilot_seed_start": PILOT_SEED, "pilot_n_per_condition": PILOT_EPISODES,
        "evaluation_seed_start": EVALUATION_SEED, "evaluation_n_per_condition": EVALUATION_EPISODES,
        "threshold_candidates": THRESHOLDS, "pilot": pilot,
        "selected_threshold": selected, "held_out": holdout}, indent=2))


if __name__ == "__main__":
    main()
