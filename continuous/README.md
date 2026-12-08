# OdorSpaces in continuous space

This folder is a continuous-space version of the OdorSpaces Replica tasks (`propane_gas_leak` and `methanol_pool_fire`). The robot's pose and actions are continuous, the gas is read from the same FDS recordings by interpolation, and depth is rendered live with habitat-sim. Scenes, splits, source candidates and FDS data are the same as in the main code.

It also holds the learners we use on it: FlashSAC with an asymmetric critic (stage A without rendering, stage B with depth), a rotating-arm inlet with a local next-step model, PPO, teacher-student baselines, and the paper method re-implemented on this simulator for comparison.

## What changes from the discrete setup

| | Discrete (main code) | Continuous (this folder) |
|---|---|---|
| Robot pose | a node of the 0.5 m graph, 4 headings | any (x, z, yaw); collisions against the habitat navmesh rasterized at 5 cm |
| Actions | turn ±90°, forward 0.5 m, stop | one action per 1 s step: speed 0–0.3 m/s, turn rate ±1 rad/s, inlet height target, declare (+ arm angle for `arm_active`) |
| Gas | FDS cells at the node | the FDS field interpolated at the inlet: trilinear in space (obstacle cells skipped), linear in time between the 0.25 s frames |
| Gas sensing | 5 inlets × 4 heights, frames sensed after each move | sensors in `odorsim/vec_env.py`; default one inlet whose height the policy controls, read every 0.25 s (4 readings per step) |
| Depth | cached images per node and heading | rendered for the exact pose (64×64, 90° FOV, camera 0.5 m high), from decimated meshes |
| Success | stop at the source node | declare within 0.5 m geodesic of the source; a wrong declaration ends the episode as a failure |
| Geodesics | graph distance | 16-neighbour Dijkstra on the 5 cm grid |
| Training | recurrent PPO | FlashSAC: 1024 environments on one GPU, 30M steps |

The evaluation protocol follows the paper's main table: the paper's 3 eval seeds with their 40 val and 40 test episodes, spawns on the 0.5 m graph with the original start-time caches, 8 saved policies of which the best on val SPL goes to test, episodes run until the recording ends. The deviations are listed at the top of `evaluate.py`: the continuous field, the 0.5 m success radius, the navmesh geodesic in SPL, deterministic actions for FlashSAC, and a fixed-seed draw of the start node.

## Setup

Use the conda environment of the main README. Building the decimated meshes also needs `pip install -r continuous/requirements.txt`.

Data, under `ODORSPACES_DATA` (see `odorsim/paths.py`):

- `download_data.sh --dataset replica --parts fds,scene_info` (the cached depth images are not used here);
- the Replica scene meshes in `<ODORSPACES_DATA>/replica/scenes/` (on request, see the main README), for depth rendering and for the navmesh.

Then build the derived files once. They go to `<ODORSPACES_DATA>/replica/contsim/` (or `ODORSPACES_CONTSIM`), and both scripts need a GPU node with habitat-sim:

```bash
export ODORSPACES_DATA=/path/to/odorspaces_data
cd continuous
PYTHONPATH=. python scripts/build_assets.py        # 5 cm navigable grid, geodesics to every source, spawn cells
PYTHONPATH=. python scripts/decimate_replica.py    # 300k-face meshes: ~1 mm depth error, ~4x faster rendering
```

If the scene data has no navmesh, `build_assets.py` computes one with habitat's default settings and saves it to `contsim/navmesh/`.

## Training and evaluation

Run everything from `continuous/` with `PYTHONPATH=.`. Each run writes `config.json`, `log.jsonl`, `ckpt.pt`, the final `policy.pt` and 8 saved policies `snap_1.pt` … `snap_8.pt` to its `--run_dir`. Training needs a GPU with about 24 GB of memory for the replay buffer (an 8 GB card runs out). On one RTX A5000 with 16 CPUs, stage A takes about 0.7 h and stage B (30M steps, depth) about 2.5 h.

```bash
FIRE="--task methanol_pool_fire --no_declare_frac 0.5"    # drop --task for propane

# Stage A: no rendering, a 32-ray range scan instead of depth (training only)
python train.py --algo flashsac --sensor single_active --seed 0 --env_steps 30e6 --slots 32 --refresh_k 8 \
  --spawn_mode uniform --pool_policy scheduled --time_stride 2 --mirror --gain 0.5 1.5 $FIRE --run_dir runs/A_s0

# Stage B on depth: from scratch, or initialized from stage A (the best row for the inlet on the robot's axis)
python train_depth.py --arm scratch --seed 0 --env_steps 30e6 --snap_agent $FIRE --run_dir runs/B_scratch_s0
python train_depth.py --arm init --stage_a runs/A_s0 --seed 0 --env_steps 30e6 --snap_agent $FIRE --run_dir runs/B_init_s0

# One inlet on a rotating arm + the local next-step model (best single-inlet result on fire)
python train_depth.py --arm scratch --sensor arm_active --world local --seed 0 --env_steps 30e6 --snap_agent $FIRE \
  --run_dir runs/arm_local_s0

# Baselines: PPO on depth, and the paper method (5 inlets x 4 heights, discrete actions) on this simulator
python train_depth_ppo.py --seed 0 --env_steps 30e6 --task methanol_pool_fire --run_dir runs/ppo_s0
python train_odorspaces.py --seed 0 --depth --task methanol_pool_fire --run_dir runs/odorspaces_s0

# Paper protocol (writes eval_paper.json / .npz into each run dir)
python evaluate.py --paper --runs runs/B_init_s0 runs/arm_local_s0
```

Other options of `train_depth.py`:

- `--arm teacher|pteacher|aacd|kick` with `--priv gas_local|gas_dist`: privileged teachers and teacher-student baselines;
- `--sensor array|plus_active|lr_active|...`: other inlet layouts (`odorsim/vec_env.py`);
- `--aux`, `--train_to_end`, `--mem_traces`, `--mem_map`: the generalization and memory variants.

`train_distill.py` holds DAgger and RMA. `python evaluate.py --help` lists the diagnostic evaluations.

## Results (paper protocol, 3 training seeds × 3 eval seeds)

| Method | Sensor | Propane SR / SPL | Fire SR / SPL |
|---|---|---|---|
| Paper method, on this simulator | 5 inlets × 4 heights | 48.1 / 30.2 | 17.5 / 8.6 |
| PPO, depth | 1 inlet + height | 86.1 / 46.2 | 27.8 / 17.0 |
| FlashSAC from scratch | 1 inlet + height | 94.7 / 61.2 | 56.4 / 28.2 |
| FlashSAC, stage A init | 1 inlet + height | 93.6 / 64.5 | 64.4 / 34.6 |
| FlashSAC from scratch | 1 inlet + height on a 0.5 m rotating arm | | 67.0 / 40.8 (5 seeds) |
| Rotating arm + local next-step model | 1 inlet + height on a 0.5 m rotating arm | | 73.0 / 46.5 (5 seeds) |

The local next-step model scores 8 step directions from the policy's own input. It is trained on the privileged critic's value of each direction, so it needs nothing privileged at test. The policy steps toward the best direction and the FlashSAC actor adds a bounded correction (`odorsim/rl/local_dir.py`).

## Code map

| File | Contents |
|---|---|
| `odorsim/paths.py` | data locations |
| `odorsim/tasks.py` | the two tasks: gas, start threshold, sensing heights, episode files |
| `odorsim/field.py`, `odorsim/gas_pool.py` | FDS field interpolation; GPU pool of recordings, swapped during training |
| `odorsim/vec_env.py` | batched environment: motion, sensors, observations, reward, spawns |
| `odorsim/depth.py`, `odorsim/depth_env.py` | habitat depth rendering workers; the depth environments |
| `odorsim/paper_graph.py` | the original 0.5 m graph and start-time caches, for paper-protocol episodes |
| `odorsim/rl/` | FlashSAC (+ depth encoder), PPO, teacher-student, local next-step model |
| `odorsim/odorspaces_method.py` | the paper method on this simulator |
| `train.py`, `train_depth.py`, `train_depth_ppo.py`, `train_distill.py`, `train_odorspaces.py`, `evaluate.py` | entry points |
| `scripts/` | derived data (`build_assets.py`, `decimate_replica.py`) and the paper episode files (`build_paper_episodes.py`) |
| `data/` | paper-protocol episodes for both tasks |
