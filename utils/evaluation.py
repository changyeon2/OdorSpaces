import json
import os
from statistics import mean, stdev

from utils.io import atomic_json_dump

SELECTION_METRIC = "average_eval_spl"

SUMMARY_METRICS = [
    "average_eval_spl",
    "average_eval_stop_success_rate",
    "average_ever_reached_success_rate",
    "average_final_distance_to_target",
    "average_time_to_target",
    "average_num_collisions",
    "average_episode_reward",
    "average_episode_length",
]
SUMMARY_STD = "sample standard deviation (ddof=1) over runs; 0 for a single run"


def episode_stats(info, episode_reward, episode_length):
    spl = float(info["spl"])
    success = spl > 0.0
    time_to_target = info["time_to_target"]
    return {
        "reward": float(episode_reward),
        "spl": spl,
        "stop_success": 1.0 if success else 0.0,
        "ever_reached_success": float(info["ever_reached_target"]),
        "time_to_target": float(time_to_target) if success and time_to_target is not None else None,
        "num_collisions": float(info["num_collisions"]),
        "final_distance_to_target": float(info["final_distance_to_target"]),
        "spawn_dist": float(info["spawn_dist"]),
        "episode_length": int(episode_length),
    }


def aggregate(stats_by_episode):
    stats = list(stats_by_episode.values())
    n = len(stats)
    if n == 0:
        raise RuntimeError("No episodes were evaluated.")

    def mean(key):
        return sum(s[key] for s in stats) / n

    success_times = [s["time_to_target"] for s in stats if s["stop_success"] > 0.0]
    return {
        "average_eval_spl": mean("spl") * 100.0,
        "average_eval_stop_success_rate": mean("stop_success") * 100.0,
        "average_ever_reached_success_rate": mean("ever_reached_success") * 100.0,
        "average_time_to_target": sum(success_times) / len(success_times) if success_times else None,
        "num_success_episodes": len(success_times),
        "average_num_collisions": mean("num_collisions"),
        "average_episode_reward": mean("reward"),
        "average_final_distance_to_target": mean("final_distance_to_target"),
        "average_episode_length": mean("episode_length"),
        "num_episodes": n,
        "per_episode_stats": {f"{scene}_{episode_id}": s for (scene, episode_id), s in stats_by_episode.items()},
    }


def print_results(results, split, agent_type, checkpoint_path):
    print("\n========== Evaluation Results ==========")
    print(f"split:      {split}")
    print(f"agent_type: {agent_type}")
    print(f"checkpoint: {checkpoint_path}")
    for key, value in results.items():
        if key == "per_episode_stats":
            continue
        print(f"{key:40s}: {round(value, 2) if isinstance(value, float) else value}")
    print("========================================\n")


def save_result_json(path, results, split, agent_type, checkpoint_path, seed):
    atomic_json_dump(
        {"split": split, "agent_type": agent_type, "checkpoint_path": checkpoint_path, "seed": seed, "results": results},
        path,
    )
    print(f"[eval] Saved result JSON: {path}")


def load_result_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            payload = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"[eval] Failed to read {path}: {exc!r}")
        return None
    results = payload.get("results") if isinstance(payload, dict) else None
    return results if isinstance(results, dict) else None


def summarize_runs(results):
    summary = {}
    for key in SUMMARY_METRICS:
        values = [float(r[key]) for r in results if r.get(key) is not None]
        summary[key] = {
            "mean": mean(values) if values else None,
            "std": (stdev(values) if len(values) > 1 else 0.0) if values else None,
            "n": len(values),
        }
    return summary


def format_summary(summary):
    lines = []
    for key, s in summary.items():
        value = "NA" if s["mean"] is None else f"{s['mean']:.2f} +- {s['std']:.2f}"
        lines.append(f"{key:40s}: {value}  (n={s['n']})")
    return "\n".join(lines)
