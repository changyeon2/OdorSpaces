#!/usr/bin/env python3
"""Training and evaluation entry point.

Training:
    python run.py --run_type train --exp_config configs/replica/propane_gas_leak/odorspaces.yaml

Evaluation (every seed in EVAL_SEEDS unless --seed is given):
    # one PPO checkpoint
    python run.py --run_type eval --exp_config <yaml> --checkpoint <trial_dir>/ckpt.80.pth --trial_idx 1
    # pick the checkpoint with the best validation SPL, then evaluate it on test
    python run.py --run_type eval --exp_config <yaml> --plot --trial_idx 1
    # rule-based agent
    python run.py --run_type eval --exp_config <baseline yaml> --agent_type chemotactic

Each evaluation (one agent/checkpoint, split and seed) runs in a fresh child
process that seeds all RNGs with the evaluation seed before building anything.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # required by torch deterministic algorithms

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch

from configuration import get_config
from ppo_trainer import PPOTrainer
from rule_based_agents import canonical_agent_type
from utils import evaluation
from utils.io import atomic_json_dump
from utils.paths import eval_result_path, evaluation_dir, new_trial_dir, trial_dir
from utils.seeding import seed_everything

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

CHECKPOINT_SELECTION_EVERY = 10

PLOT_METRICS = {
    "average_eval_stop_success_rate": "Stop Success Rate (%)",
    "average_ever_reached_success_rate": "Ever Reached Target Rate (%)",
    "average_episode_reward": "Avg Episode Reward",
    "average_eval_spl": "Avg SPL",
    "average_final_distance_to_target": "Avg Final Distance to Target (m)",
    "average_time_to_target": "Avg Time to Target, successful episodes (FDS frames)",
    "average_num_collisions": "Avg # Collisions",
}
HIGHER_IS_BETTER = {"average_eval_stop_success_rate", "average_ever_reached_success_rate", "average_eval_spl", "average_episode_reward"}


def habitat_sim_flag(value):
    if value is None:
        return None
    return {"on": True, "off": False}[value]


def run_train(args):
    config = get_config(args.exp_config, "train", use_habitat_sim=habitat_sim_flag(args.habitat_sim))
    seed_everything(config.TRAINING_SEED)
    config.seed = config.TRAINING_SEED
    run_dir, trial_idx = new_trial_dir(config)
    print(f"[train] training seed: {config.TRAINING_SEED}")
    print(f"[train] trial {trial_idx}: {run_dir}")
    torch.set_num_threads(1)
    PPOTrainer(config).train(run_dir)


def run_child_evaluation(args):
    seed_everything(args.seed)
    config = get_config(args.exp_config, "eval", agent_type=args.agent_type, use_habitat_sim=habitat_sim_flag(args.habitat_sim))
    config.seed = args.seed
    torch.set_num_threads(1)
    PPOTrainer(config).eval(
        agent_type=args.agent_type,
        split=args.split,
        checkpoint_path=args.checkpoint,
        result_path=args.result_path,
        eval_dir=args.eval_dir,
        trial_idx=args.trial_idx,
        get_gas_map=args.get_gas_map,
    )


def evaluate_in_subprocess(args, seed, split, checkpoint_path, result_path, eval_dir):
    if os.path.exists(result_path):
        os.remove(result_path)

    command = [
        sys.executable, "-u", os.path.abspath(__file__), "--child_eval",
        "--run_type", "eval",
        "--exp_config", args.exp_config,
        "--agent_type", args.agent_type,
        "--seed", str(seed),
        "--split", split,
        "--trial_idx", str(args.trial_idx),
        "--result_path", result_path,
        "--eval_dir", eval_dir,
    ]
    if checkpoint_path is not None:
        command += ["--checkpoint", checkpoint_path]
    if args.get_gas_map:
        command.append("--get_gas_map")
    if args.habitat_sim is not None:
        command += ["--habitat_sim", args.habitat_sim]

    name = os.path.basename(checkpoint_path) if checkpoint_path else args.agent_type
    print(f"\n[eval] START {name} split={split} seed={seed}", flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in process.stdout:
        print(f"[{name}] {line}", end="", flush=True)
    process.stdout.close()
    returncode = process.wait()
    print(f"[eval] END {name} returncode={returncode}", flush=True)

    result = evaluation.load_result_json(result_path)
    if returncode != 0:
        # A crash during Habitat/OpenGL teardown after the JSON was written is tolerated.
        print(f"[eval] child exited with code {returncode}; result JSON {'found' if result else 'missing'}", file=sys.stderr)
    return result


def _checkpoint_index(filename):
    parts = os.path.basename(filename).split(".")
    if len(parts) != 3 or parts[0] != "ckpt" or parts[2] != "pth":
        raise ValueError(f"Checkpoint filename must look like 'ckpt.N.pth': {filename}")
    return int(parts[1])


def select_and_test_checkpoint(args, config, seed, eval_dir, results_dir):
    ckpt_dir = trial_dir(config, args.trial_idx)
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint folder does not exist: {ckpt_dir}")
    checkpoints = sorted(
        (f for f in os.listdir(ckpt_dir) if f.endswith(".pth") and _checkpoint_index(f) % CHECKPOINT_SELECTION_EVERY == 0),
        key=_checkpoint_index,
    )
    if not checkpoints:
        raise FileNotFoundError(f"No ckpt.N.pth with N % {CHECKPOINT_SELECTION_EVERY} == 0 in {ckpt_dir}")

    steps_per_checkpoint = config.CHECKPOINT_INTERVAL * config.NUM_PROCESSES * config.RL.PPO.num_steps
    print(f"\n[eval] seed={seed}: validating {checkpoints} from {ckpt_dir}")

    def validate(filename):
        path = os.path.join(ckpt_dir, filename)
        result = evaluate_in_subprocess(args, seed, "val", path, eval_result_path(results_dir, "val", path, args.agent_type), eval_dir)
        return _checkpoint_index(filename) * steps_per_checkpoint, path, result

    validation, paths, failed = {}, {}, []
    with ThreadPoolExecutor(max_workers=min(max(1, args.num_parallel_ckpts), len(checkpoints))) as pool:
        futures = {pool.submit(validate, f): f for f in checkpoints}
        for future in as_completed(futures):
            try:
                step, path, result = future.result()
            except Exception as exc:
                print(f"[eval] {futures[future]} failed: {exc!r}", file=sys.stderr)
                result = None
            if result is None:
                failed.append(futures[future])
                continue
            validation[step], paths[step] = result, path

    if not validation:
        raise RuntimeError(f"No valid validation results. Failed checkpoints: {failed}")

    best_step = max(validation, key=lambda s: (float(validation[s][evaluation.SELECTION_METRIC]), s))
    best_checkpoint = paths[best_step]
    print(f"[eval] best checkpoint: {best_checkpoint} (step {best_step}, val SPL {validation[best_step][evaluation.SELECTION_METRIC]:.4f})")

    test_result = evaluate_in_subprocess(args, seed, "test", best_checkpoint, eval_result_path(results_dir, "test", best_checkpoint, args.agent_type), eval_dir)
    if test_result is None:
        raise RuntimeError(f"Selected checkpoint failed on test: {best_checkpoint}")

    summary = {
        "test_seed": seed,
        "training_seed": config.TRAINING_SEED,
        "trial_idx": args.trial_idx,
        "checkpoint_folder": ckpt_dir,
        "checkpoint_filter": f"ckpt_index % {CHECKPOINT_SELECTION_EVERY} == 0",
        "failed_checkpoints": failed,
        "selection_metric": evaluation.SELECTION_METRIC,
        "selection_tie_break": "larger step",
        "best_step": best_step,
        "best_checkpoint": best_checkpoint,
        "best_validation_result": validation[best_step],
        "validation_result_by_step": validation,
        "test_result": test_result,
    }
    plot_validation_curves(validation, os.path.join(eval_dir, "plots"))
    return summary


def plot_validation_curves(validation, output_dir):
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    steps = sorted(validation)
    columns = 3
    rows = (len(PLOT_METRICS) + columns - 1) // columns
    figure = plt.figure(figsize=(6 * columns, 4 * rows))
    grid = gridspec.GridSpec(rows, columns, figure=figure, hspace=0.45, wspace=0.35)

    for index, (metric, label) in enumerate(PLOT_METRICS.items()):
        points = [(s, validation[s].get(metric)) for s in steps if validation[s].get(metric) is not None]
        if not points:
            continue
        xs, ys = zip(*points)
        axis = figure.add_subplot(grid[index // columns, index % columns])
        axis.plot(xs, ys, marker="o", linewidth=1.8, markersize=4)
        axis.set_title(label, fontsize=10, fontweight="bold")
        axis.set_xlabel("Checkpoint Step", fontsize=8)
        axis.tick_params(labelsize=7)
        axis.grid(True, linestyle="--", alpha=0.5)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1e6:.0f}M"))
        best = max(ys) if metric in HIGHER_IS_BETTER else min(ys)
        axis.text(0.98, 0.98, f"best: {best:.3f}", transform=axis.transAxes, ha="right", va="top", fontsize=7, color="crimson",
                  bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="crimson", alpha=0.8))

    figure.suptitle("Validation Checkpoint Performance", fontsize=14, fontweight="bold", y=1.01)
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "validation_metrics.png")
    figure.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(figure)
    print(f"[plot] Saved: {path}")


def run_eval(args):
    config = get_config(args.exp_config, "eval", agent_type=args.agent_type, use_habitat_sim=habitat_sim_flag(args.habitat_sim))
    if args.agent_type == "ppo" and not args.plot and args.checkpoint is None:
        raise ValueError("PPO evaluation needs --checkpoint <path> or --plot")
    if args.agent_type != "ppo" and (args.plot or args.checkpoint):
        raise ValueError("--plot/--checkpoint are only valid for --agent_type ppo")

    seeds = [args.seed] if args.seed is not None else list(config.EVAL_SEEDS)
    per_seed = {}
    for seed in seeds:
        eval_dir = evaluation_dir(config, args.agent_type, seed, args.trial_idx)
        os.makedirs(eval_dir, exist_ok=True)
        results_dir = eval_dir if args.output_json else tempfile.mkdtemp(prefix="odorspaces_eval_")
        try:
            if args.plot:
                summary = select_and_test_checkpoint(args, config, seed, eval_dir, results_dir)
                result = summary["test_result"]
                checkpoint = summary["best_checkpoint"]
                if args.output_json:
                    with open(os.path.join(eval_dir, "summary.json"), "w") as f:
                        json.dump(summary, f, indent=4)
            else:
                checkpoint = os.path.abspath(args.checkpoint) if args.checkpoint else None
                result = evaluate_in_subprocess(args, seed, args.split, checkpoint, eval_result_path(results_dir, args.split, checkpoint, args.agent_type), eval_dir)
                if result is None:
                    raise RuntimeError(f"Evaluation failed (agent={args.agent_type}, seed={seed})")
        finally:
            if not args.output_json:
                shutil.rmtree(results_dir, ignore_errors=True)

        printable = {k: v for k, v in result.items() if k != "per_episode_stats"}
        print(f"\n========== Final result: {args.agent_type}, seed {seed} ==========")
        print(json.dumps(printable, indent=4))
        print(f"Outputs: {eval_dir}")
        per_seed[seed] = {"checkpoint": checkpoint, "result": printable}

    write_final_result(args, config, seeds, per_seed, os.path.dirname(eval_dir))


def write_final_result(args, config, seeds, per_seed, output_dir):
    split = "test" if args.plot else args.split
    summary = evaluation.summarize_runs([per_seed[s]["result"] for s in seeds])
    print(f"\n========== Final result over {len(seeds)} evaluation seed(s): {args.agent_type}, {split} ==========")
    print(evaluation.format_summary(summary))
    if args.seed is not None:
        print("(single --seed run: final_result.json is not written)")
        return
    path = os.path.join(output_dir, "final_result.json")
    payload = {
        "dataset": config.SCENE_DATASET,
        "task": config.TASK,
        "config_name": config.CONFIG_NAME,
        "exp_config": args.exp_config,
        "agent_type": args.agent_type,
        "split": split,
        "checkpoint_selection": "best validation SPL per seed" if args.plot else "fixed",
        "training_seed": config.TRAINING_SEED if args.agent_type == "ppo" else None,
        "trial_idx": args.trial_idx if args.agent_type == "ppo" else None,
        "eval_seeds": list(seeds),
        "std": evaluation.SUMMARY_STD,
        "summary": summary,
        "per_seed": {str(s): per_seed[s] for s in seeds},
    }
    atomic_json_dump(payload, path)
    print(f"Saved: {path}")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_type", choices=["train", "eval"], required=True)
    p.add_argument("--exp_config", required=True, help="Experiment YAML.")
    p.add_argument("--habitat_sim", choices=["on", "off"], default=None,
                   help="Override USE_HABITAT_SIM: off = cached depth images only, on = Habitat-Sim rendering.")
    p.add_argument("--agent_type", default="ppo",
                   help="ppo, biomimetic, chemotactic, temporal_gradient or random_walk.")
    p.add_argument("--seed", type=int, default=None, help="Evaluate only this seed instead of EVAL_SEEDS.")
    p.add_argument("--trial_idx", type=int, default=1, help="PPO training trial to evaluate (trial_<K> directory).")
    p.add_argument("--checkpoint", default=None, help="Evaluate this PPO checkpoint.")
    p.add_argument("--plot", action="store_true",
                   help="PPO: evaluate ckpt.10/20/30/... of the trial on val, test the best-SPL one, plot val curves.")
    p.add_argument("--split", choices=["val", "test"], default="test", help="Split for single-checkpoint/rule-based evaluation.")
    p.add_argument("--num_parallel_ckpts", type=int, default=5, help="Validation evaluations run in parallel with --plot.")
    p.add_argument("--get_gas_map", action="store_true", help="Save videos and trajectory plots.")
    p.add_argument("--output_json", action="store_true", help="Keep per-run result JSONs and summary.json.")
    p.add_argument("--child_eval", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--result_path", default=None, help=argparse.SUPPRESS)
    p.add_argument("--eval_dir", default=None, help=argparse.SUPPRESS)
    return p


def main():
    args = build_parser().parse_args()
    args.exp_config = os.path.abspath(args.exp_config)
    args.agent_type = canonical_agent_type(args.agent_type)
    if args.run_type == "train":
        run_train(args)
    elif args.child_eval:
        run_child_evaluation(args)
    else:
        run_eval(args)

if __name__ == "__main__":
    main()
