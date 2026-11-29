import os
import re

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TRIAL_PATTERN = re.compile(r"^trial_(\d+)$")


def data_root():
    return os.path.abspath(os.path.expanduser(os.environ.get("ODORSPACES_DATA") or os.path.join(REPO_ROOT, "data")))


def output_root():
    return os.path.abspath(
        os.path.expanduser(os.environ.get("ODORSPACES_OUTPUT_ROOT") or os.path.join(REPO_ROOT, "outputs"))
    )


def resolve_path(value):
    value = str(value).replace("${ODORSPACES_DATA}", data_root()).replace("$ODORSPACES_DATA", data_root())
    value = os.path.expanduser(os.path.expandvars(value))
    if not os.path.isabs(value):
        value = os.path.join(REPO_ROOT, value)
    return os.path.abspath(value)


def _experiment_dir(config):
    return os.path.join(config.SCENE_DATASET, config.TASK, config.CONFIG_NAME)


def training_seed_dir(config):
    return os.path.join(output_root(), "checkpoints", _experiment_dir(config), f"train_seed_{config.TRAINING_SEED}")


def trial_dir(config, trial_idx):
    if int(trial_idx) < 1:
        raise ValueError("--trial_idx must be >= 1")
    return os.path.join(training_seed_dir(config), f"trial_{int(trial_idx)}")


def new_trial_dir(config):
    root = training_seed_dir(config)
    os.makedirs(root, exist_ok=True)
    used = [int(m.group(1)) for name in os.listdir(root) for m in [_TRIAL_PATTERN.match(name)] if m]
    trial_idx = max(used, default=0) + 1
    path = os.path.join(root, f"trial_{trial_idx}")
    os.makedirs(path)
    return path, trial_idx


def evaluation_dir(config, agent_type, test_seed, trial_idx=None):
    parts = [output_root(), "evaluation", config.SCENE_DATASET, config.TASK, agent_type, config.CONFIG_NAME]
    if agent_type == "ppo":
        parts += [f"train_seed_{config.TRAINING_SEED}", f"trial_{int(trial_idx)}"]
    parts.append(f"test_seed_{test_seed}")
    return os.path.join(*parts)


def trajectory_comparison_dir(config, test_seed, split):
    return os.path.join(
        output_root(), "evaluation", config.SCENE_DATASET, config.TASK, "trajectory_comparisons",
        f"test_seed_{test_seed}", split,
    )


def checkpoint_tag(checkpoint_path):
    return "no_ckpt" if checkpoint_path is None else os.path.basename(checkpoint_path).replace(".pth", "")


def eval_result_path(eval_dir, split, checkpoint_path, agent_type):
    tag = agent_type if checkpoint_path is None else checkpoint_tag(checkpoint_path)
    return os.path.join(eval_dir, "results", f"{split}_{tag}.json")


def run_key(config, agent_type, trial_idx, checkpoint_path):
    if agent_type == "ppo":
        return f"{config.CONFIG_NAME}__train_seed_{config.TRAINING_SEED}__trial_{trial_idx}__{checkpoint_tag(checkpoint_path)}"
    return config.CONFIG_NAME
