"""The two OdorSpaces Replica tasks, with the settings of the paper's configs (replica_<gas>_ours_best_*.yaml).

- propane_gas_leak: heavy gas pooling near the floor; sensing planes ground+0 / 0.5 / 1.0 / 1.5 m, start threshold
  0.05 kg/m^3, 10 frames sensed per action.
- methanol_pool_fire: CO2 from a methanol pool fire, a buoyant plume and a ceiling layer; sensing planes ground+0.5 /
  1.0 / 1.5 / 2.0 m (the original refuses planes below 0.5 m: the fire box holds placeholder values there), start
  threshold 0.002 kg/m^3, 4 frames sensed per action.

Both tasks use the same scenes, sources, FDS grid and the propane obstacle mask (env.py reads
propane_gas_leak/fds_obst_mask.npy for both). `env` holds the EnvConfig fields that differ per task; the single
inlet's height range follows each task's sensing planes.
"""
from odorsim import paths

TASKS = {
    "propane_gas_leak": dict(
        gas="PROPANE",
        export=paths.fds_dir("propane_gas_leak"),
        threshold=0.05, wait=10, heights=(0.0, 0.5, 1.0, 1.5),
        fill_source=True,  # the source cell reads 0; env.py fills it from its fluid neighbours (propane only)
        hit_layers=(0, 8),  # FDS layers (0.2 m) checked for the training start time: 0-1.6 m
        episodes="paper_episodes.json",
        env=dict(h_min=0.1, h_max=1.5, h_fixed=0.5, array_heights=(0.1, 0.5, 1.0, 1.5), start_threshold=0.05, nz=9)),
    "methanol_pool_fire": dict(
        gas="CO2",
        export=paths.fds_dir("methanol_pool_fire"),
        threshold=0.002, wait=4, heights=(0.5, 1.0, 1.5, 2.0),
        fill_source=False,
        hit_layers=(2, 11),  # 0.4-2.2 m, around the sensing planes
        episodes="paper_episodes_methanol_pool_fire.json",
        env=dict(h_min=0.5, h_max=2.0, h_fixed=1.0, array_heights=(0.5, 1.0, 1.5, 2.0), start_threshold=0.002, nz=11)),
}
DEFAULT = "propane_gas_leak"


def env_kwargs(task):
    """EnvConfig fields for a task."""
    return dict(task=task, **TASKS[task]["env"])


def hit_cache(task, n):
    """File name of the original code's start-time cache (scene_info/<scene>/) for a graph of n nodes."""
    t = TASKS[task]
    planes = "-".join(f"ground+{h}" for h in t["heights"])
    return (f"min_gas_threshold_cache_task_{task}_gas_{t['gas']}_threshold_{t['threshold']}_wait_{t['wait']}_"
            f"gridcell_0.5_vertical_{planes}_npos_{n}.pkl")
