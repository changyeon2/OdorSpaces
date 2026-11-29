import copy
import math
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml
from easydict import EasyDict as edict
from habitat_sim.utils.settings import default_sim_settings

from policy import normalize_policy_architecture
from utils.paths import resolve_path

SUPPORTED_SCENE_DATASETS = {"replica", "mp3d"}
SUPPORTED_TASKS = {"methanol_pool_fire": "CO2", "propane_gas_leak": "PROPANE"}
SUPPORTED_GAS_STATS = {"max", "mean"}
SUPPORTED_WANDB_MODES = {"online", "offline", "disabled"}
VALID_GAS_GRID_POSITIONS = {"center", "front", "right", "left", "back"}
VERTICAL_POSITION_PATTERN = re.compile(r"^\s*(ground)\s*(?:([+-])\s*(\d+(?:\.\d+)?|\.\d+))?\s*$")

REWARD_PROFILES = {"odorspaces_shaped", "plume_discovery"}
SHAPED_REWARD_FLAGS = ("USE_DISTANCE_REWARD", "USE_STOP_REWARD")

IMAGE_WIDTH = 128
IMAGE_HEIGHT = 128

PPO_FLOAT_KEYS = ("clip_param", "value_loss_coef", "entropy_coef", "lr", "eps", "max_grad_norm", "gamma", "tau")
PPO_INT_KEYS = ("ppo_epoch", "num_mini_batch", "num_steps", "hidden_size", "reward_window_size")
PPO_BOOL_KEYS = ("use_gae", "use_linear_clip_decay", "use_lr_scheduler")


class ConfigError(ValueError):
    pass


def _require(cfg, key, ctx="config"):
    if key not in cfg or cfg[key] is None:
        raise ConfigError(f"Missing required key: {ctx}.{key}")
    return cfg[key]


def _bool(cfg, key, ctx="config"):
    value = _require(cfg, key, ctx)
    if type(value) is not bool:
        raise ConfigError(f"{ctx}.{key} must be true/false, got {value!r}")
    return value


def _int(cfg, key, ctx="config", minimum=None):
    value = _require(cfg, key, ctx)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{ctx}.{key} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{ctx}.{key} must be >= {minimum}, got {value}")
    return value


def _float(cfg, key, ctx="config", minimum=None, maximum=None, positive=False):
    value = _require(cfg, key, ctx)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{ctx}.{key} must be a finite number, got {value!r}")
    value = float(value)
    if positive and value <= 0.0:
        raise ConfigError(f"{ctx}.{key} must be > 0, got {value}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{ctx}.{key} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{ctx}.{key} must be <= {maximum}, got {value}")
    return value


def _str(cfg, key, ctx="config"):
    value = _require(cfg, key, ctx)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{ctx}.{key} must be a non-empty string, got {value!r}")
    return value.strip()


def _choice(cfg, key, choices, ctx="config"):
    value = _str(cfg, key, ctx).lower()
    if value not in choices:
        raise ConfigError(f"{ctx}.{key} must be one of {sorted(choices)}, got {value!r}")
    return value


def _seq(cfg, key, ctx="config"):
    value = _require(cfg, key, ctx)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigError(f"{ctx}.{key} must be a list, got {value!r}")
    return list(value)


def _is_multiple_of_half(value):
    return abs(value * 2.0 - round(value * 2.0)) < 1e-9


def _scene_names(cfg, key):
    names = [str(n).strip() for n in _seq(cfg, key)]
    if not names or any(not n for n in names):
        raise ConfigError(f"{key} must be a non-empty list of scene names")
    if len(names) != len(set(names)):
        raise ConfigError(f"{key} contains duplicate scene names: {names}")
    return names


def _parse_gas_grid_positions(value):
    positions = [token.strip() for token in str(value).split(",")]
    invalid = [p for p in positions if p not in VALID_GAS_GRID_POSITIONS]
    if invalid:
        raise ConfigError(f"Invalid GAS_GRID_POSITIONS {invalid}; allowed: {sorted(VALID_GAS_GRID_POSITIONS)}")
    return positions


def _parse_vertical_positions(value, task):
    parsed = []
    for token in str(value).split(","):
        match = VERTICAL_POSITION_PATTERN.fullmatch(token.strip())
        if match is None:
            raise ConfigError(f"Invalid VERTICAL_GAS_POSITIONS entry: {token!r}")
        key, sign, number = match.groups()
        offset = float(number) * (1.0 if sign == "+" else -1.0) if number is not None else 0.0
        if offset < 0.0 or not _is_multiple_of_half(offset):
            # Offsets below 0.5 m can collapse onto the same 0.2 m FDS cell.
            raise ConfigError(f"VERTICAL_GAS_POSITIONS offsets must be non-negative multiples of 0.5 m, got {token!r}")
        if task == "methanol_pool_fire" and offset < 0.5:
            # At ground level the fire-source box holds placeholder FDS values.
            raise ConfigError("methanol_pool_fire requires every VERTICAL_GAS_POSITIONS entry to be >= ground+0.5")
        parsed.append((key, offset))
    if len(parsed) != len(set(parsed)):
        raise ConfigError(f"VERTICAL_GAS_POSITIONS contains duplicates: {parsed}")
    return parsed


def _validate_ppo(cfg):
    ppo = _require(_require(cfg, "RL"), "PPO", "config.RL")
    ctx = "config.RL.PPO"
    for key in PPO_FLOAT_KEYS:
        _float(ppo, key, ctx, minimum=0.0)
    for key in PPO_INT_KEYS:
        _int(ppo, key, ctx, minimum=1)
    for key in PPO_BOOL_KEYS:
        _bool(ppo, key, ctx)

    num_processes = _int(cfg, "NUM_PROCESSES", minimum=1)
    if num_processes % ppo["num_mini_batch"] != 0:
        raise ConfigError(f"NUM_PROCESSES={num_processes} must be divisible by RL.PPO.num_mini_batch={ppo['num_mini_batch']}")
    for key in ("NUM_UPDATES", "LOG_INTERVAL", "CHECKPOINT_INTERVAL"):
        _int(cfg, key, minimum=1)


def _validate(cfg, is_ppo):
    cfg.SCENE_DATASET = _choice(cfg, "SCENE_DATASET", SUPPORTED_SCENE_DATASETS)
    cfg.TASK = _choice(cfg, "TASK", set(SUPPORTED_TASKS))
    cfg.GAS_TYPE = _str(cfg, "GAS_TYPE").upper()
    if cfg.GAS_TYPE != SUPPORTED_TASKS[cfg.TASK]:
        raise ConfigError(f"TASK={cfg.TASK} requires GAS_TYPE={SUPPORTED_TASKS[cfg.TASK]}, got {cfg.GAS_TYPE}")

    cfg.EVAL_SEEDS = [int(s) for s in _seq(cfg, "EVAL_SEEDS")]
    if not cfg.EVAL_SEEDS:
        raise ConfigError("EVAL_SEEDS must contain at least one seed")
    _bool(cfg, "USE_HABITAT_SIM")
    _int(cfg, "TORCH_GPU_ID", minimum=0)
    _int(cfg, "SIMULATOR_GPU_ID", minimum=0)

    for key in ("FDS_CONFIG_PATH", "FDS_EXPORTED_SLICES_FOLDER_PATH", "SCENE_INFO_PATH", "IMAGE_OBS_CACHE_PATH",
                "SCENE_CONFIG_FILE_TEMPLATE"):
        cfg[key] = resolve_path(_str(cfg, key))
    dataset_config = _str(cfg, "DATASET_CONFIG_PATH")
    cfg.DATASET_CONFIG_PATH = dataset_config if dataset_config == "default" else resolve_path(dataset_config)
    if "FILL_THIS_SCENE_NAME" not in cfg.SCENE_CONFIG_FILE_TEMPLATE:
        raise ConfigError("SCENE_CONFIG_FILE_TEMPLATE must contain 'FILL_THIS_SCENE_NAME'")
    for key in ("FDS_CONFIG_PATH",):
        if not os.path.isfile(cfg[key]):
            raise FileNotFoundError(f"{key} does not exist: {cfg[key]}")
    for key in ("FDS_EXPORTED_SLICES_FOLDER_PATH", "SCENE_INFO_PATH", "IMAGE_OBS_CACHE_PATH"):
        if not os.path.isdir(cfg[key]):
            raise FileNotFoundError(f"{key} does not exist: {cfg[key]} (is ODORSPACES_DATA set?)")

    cfg.TRAIN_SCENE_NAMES = _scene_names(cfg, "TRAIN_SCENE_NAMES")
    cfg.VAL_SCENE_NAMES = _scene_names(cfg, "VAL_SCENE_NAMES")
    cfg.TEST_SCENE_NAMES = _scene_names(cfg, "TEST_SCENE_NAMES")
    splits = {"train": cfg.TRAIN_SCENE_NAMES, "val": cfg.VAL_SCENE_NAMES, "test": cfg.TEST_SCENE_NAMES}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sorted(set(splits[a]) & set(splits[b]))
        if overlap:
            raise ConfigError(f"{a} and {b} scenes overlap: {overlap}")
    _int(cfg, "VAL_EPISODES_PER_SCENE", minimum=1)
    _int(cfg, "TEST_EPISODES_PER_SCENE", minimum=1)

    _float(cfg, "FORWARD_DISTANCE", positive=True)
    _int(cfg, "MOVE_TIME", minimum=0)
    _int(cfg, "WAIT_TIME", minimum=1)
    cfg.GAS_GRID_POSITIONS_PARSED = _parse_gas_grid_positions(_str(cfg, "GAS_GRID_POSITIONS"))
    _float(cfg, "GAS_GRID_CELL_SIZE", positive=True)
    cfg.VERTICAL_GAS_POSITIONS_PARSED = _parse_vertical_positions(_str(cfg, "VERTICAL_GAS_POSITIONS"), cfg.TASK)
    _bool(cfg, "USE_DEPTH")
    if _bool(cfg, "USE_GPS_QUEUE"):
        _int(cfg, "GPS_QUEUE_LENGTH", minimum=1)
    elif _int(cfg, "GPS_QUEUE_LENGTH", minimum=0) != 0:
        raise ConfigError("GPS_QUEUE_LENGTH must be 0 when USE_GPS_QUEUE is false")

    _bool(cfg, "USE_MIN_GAS_THRESHOLD")
    _float(cfg, "START_GAS_THRESHOLD", minimum=0.0)
    _float(cfg, "EVAL_MAX_SPAWN_DISTANCE", positive=True)

    profile = _str(cfg, "REWARD_PROFILE").lower()
    if profile not in REWARD_PROFILES:
        raise ConfigError(f"REWARD_PROFILE must be one of {sorted(REWARD_PROFILES)}, got {profile!r}")
    cfg.REWARD_PROFILE = profile
    if profile == "odorspaces_shaped":
        for key in SHAPED_REWARD_FLAGS:
            _bool(cfg, key)
    elif any(key in cfg for key in SHAPED_REWARD_FLAGS):
        raise ConfigError(f"{list(SHAPED_REWARD_FLAGS)} must not be set when REWARD_PROFILE=plume_discovery")

    if "GAS_STAT" in cfg:
        cfg.GAS_STAT = _choice(cfg, "GAS_STAT", SUPPORTED_GAS_STATS)

    if is_ppo:
        cfg.TRAINING_SEED = _int(cfg, "TRAINING_SEED", minimum=0)
        cfg.WANDB_MODE = _choice(cfg, "WANDB_MODE", SUPPORTED_WANDB_MODES)
        cfg.POLICY_ARCHITECTURE = normalize_policy_architecture(_str(cfg, "POLICY_ARCHITECTURE"))
        _bool(cfg, "USE_RECURRENT_MEMORY")

        _bool(cfg, "USE_CURRICULUM_LEARNING")
        distances = [_float({"d": d}, "d", "CURRICULUM_DISTANCES", positive=True) for d in _seq(cfg, "CURRICULUM_DISTANCES")]
        if not distances or not all(_is_multiple_of_half(d) for d in distances):
            raise ConfigError("CURRICULUM_DISTANCES must be a non-empty list of multiples of 0.5 m")
        cfg.CURRICULUM_DISTANCES = distances
        _validate_ppo(cfg)
    elif "GAS_STAT" not in cfg:
        raise ConfigError("Rule-based agent configs must set GAS_STAT (max or mean)")


def _build_sim_settings(cfg, run_type, use_habitat_sim):
    s = copy.deepcopy(default_sim_settings)
    s.update(
        scene_dataset_config_file=cfg.DATASET_CONFIG_PATH,
        enable_physics=True,
        num_environments=1,
        enable_batch_renderer=False,
        default_agent_navmesh=False,
        enable_hbao=False,
        gpu_device_id=int(cfg.SIMULATOR_GPU_ID),
        width=IMAGE_WIDTH,
        height=IMAGE_HEIGHT,
    )
    s.update(
        USE_HABITAT_SIM=bool(use_habitat_sim),
        TASK=cfg.TASK,
        GAS_TYPE=cfg.GAS_TYPE,
        RUN_TYPE="train" if run_type == "train" else None,
        EVAL=run_type == "eval",
        TRAIN_SCENE_NAMES=list(cfg.TRAIN_SCENE_NAMES),
        VAL_SCENE_NAMES=list(cfg.VAL_SCENE_NAMES),
        TEST_SCENE_NAMES=list(cfg.TEST_SCENE_NAMES),
        SCENE_CONFIG_FILE_TEMPLATE=cfg.SCENE_CONFIG_FILE_TEMPLATE,
        SCENE_INFO_PATH=cfg.SCENE_INFO_PATH,
        FDS_EXPORTED_SLICES_FOLDER_PATH=cfg.FDS_EXPORTED_SLICES_FOLDER_PATH,
        IMAGE_OBS_CACHE_PATH=cfg.IMAGE_OBS_CACHE_PATH,
        FORWARD_DISTANCE=float(cfg.FORWARD_DISTANCE),
        EVAL_MAX_SPAWN_DISTANCE=float(cfg.EVAL_MAX_SPAWN_DISTANCE),
        GAS_GRID_CELL_SIZE=float(cfg.GAS_GRID_CELL_SIZE),
        GAS_GRID_POSITIONS=list(cfg.GAS_GRID_POSITIONS_PARSED),
        VERTICAL_GAS_POSITIONS=list(cfg.VERTICAL_GAS_POSITIONS_PARSED),
        WAIT_TIME=int(cfg.WAIT_TIME),
        MOVE_TIME=int(cfg.MOVE_TIME),
        USE_GPS_QUEUE=cfg.USE_GPS_QUEUE,
        GPS_QUEUE_LENGTH=int(cfg.GPS_QUEUE_LENGTH),
        USE_DEPTH=cfg.USE_DEPTH,
        REWARD_PROFILE=cfg.REWARD_PROFILE,
        USE_MIN_GAS_THRESHOLD=cfg.USE_MIN_GAS_THRESHOLD,
        START_GAS_THRESHOLD=float(cfg.START_GAS_THRESHOLD),
    )
    if cfg.REWARD_PROFILE == "odorspaces_shaped":
        s.update(USE_DISTANCE_REWARD=cfg.USE_DISTANCE_REWARD, USE_STOP_REWARD=cfg.USE_STOP_REWARD)
    if "CURRICULUM_DISTANCES" in cfg:
        s.update(
            USE_CURRICULUM_LEARNING=cfg.USE_CURRICULUM_LEARNING,
            CURRICULUM_DISTANCES=sorted(cfg.CURRICULUM_DISTANCES),
        )
    return s


def _check_scene_files(cfg):
    paths = [cfg.SCENE_CONFIG_FILE_TEMPLATE.replace("FILL_THIS_SCENE_NAME", scene)
             for scene in (*cfg.TRAIN_SCENE_NAMES, *cfg.VAL_SCENE_NAMES, *cfg.TEST_SCENE_NAMES)]
    if cfg.DATASET_CONFIG_PATH != "default":
        paths.append(cfg.DATASET_CONFIG_PATH)
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(
            f"Scene files for --habitat_sim on not found ({len(missing)} missing, e.g. {missing[0]}). "
            "The scene meshes are shared on request after agreeing to the Replica / Matterport3D terms; "
            "see \"Scene meshes\" in the README (https://github.com/changyeon2/OdorSpaces#scene-meshes). "
            "With --habitat_sim off, the cached depth images are used and no scene files are needed."
        )


def get_config(yaml_path, run_type, agent_type="ppo", use_habitat_sim=None):
    if run_type not in ("train", "eval"):
        raise ConfigError(f"run_type must be 'train' or 'eval', got {run_type!r}")

    yaml_path = os.path.abspath(os.path.expanduser(yaml_path))
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, Mapping):
        raise ConfigError(f"Top-level YAML content must be a mapping: {yaml_path}")

    cfg = edict(data)
    is_ppo = run_type == "train" or agent_type == "ppo"
    _validate(cfg, is_ppo)

    cfg.CONFIG_PATH = yaml_path
    cfg.CONFIG_NAME = Path(yaml_path).stem
    if use_habitat_sim is None:
        use_habitat_sim = cfg.USE_HABITAT_SIM
    cfg.USE_HABITAT_SIM = bool(use_habitat_sim)
    if cfg.USE_HABITAT_SIM:
        _check_scene_files(cfg)
    cfg.sim_settings = _build_sim_settings(cfg, run_type, cfg.USE_HABITAT_SIM)
    return cfg
