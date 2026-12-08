<p align="center">
  <a href="https://odorspaces.github.io/">
    <img src="https://odorspaces.github.io/assets/favicon.svg" width="64" height="64" alt="OdorSpaces logo">
  </a>
</p>

<h1 align="center">OdorSpaces</h1>

<p align="center">
  <strong>Visual-Olfactory Embodied Navigation in 3D Environments</strong>
  <br>
  <strong>CoRL 2026</strong>
</p>

<p align="center">
  <a href="https://changyeon2.github.io/">Changyeon Lee</a> ·
  <a href="https://colinyu1.github.io/">Kelin Yu</a> ·
  Zheng Wei · Shuna Ni ·
  <a href="https://ruohangao.github.io/">Ruohan Gao</a>
  <br>
  University of Maryland, College Park
</p>

<p align="center">
  <a href="https://odorspaces.github.io/"><img src="https://img.shields.io/badge/Project-Page-17243c?style=flat-square" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2611.05738"><img src="https://img.shields.io/badge/arXiv-2611.05738-B31B1B?style=flat-square&amp;logo=arxiv&amp;logoColor=white" alt="Paper on arXiv"></a>
</p>

<p align="center"><em>See the scene. Smell the source.</em></p>

<p align="center">
  <a href="https://odorspaces.github.io/#project-video">
    <img src="https://odorspaces.github.io/assets/videos/project-demo-poster.jpg" width="880" alt="OdorSpaces demo: a robot navigating a 3D indoor environment with a simulated gas-density field">
  </a>
  <br>
  <a href="https://odorspaces.github.io/#project-video">Watch the demo</a>
</p>

## Overview

OdorSpaces integrates odor transport simulation from the Fire Dynamics Simulator (FDS) with Habitat-Sim for visual-olfactory embodied navigation. This repository provides experiment configurations and training and evaluation code for OdorSpaces, DRT-RL, and rule-based navigation agents.

## Dataset downloads

The data are hosted at `https://obj.umiacs.umd.edu/odorspaces/`. The full set is about 3.1 TB:

| Dataset | FDS `propane_gas_leak` | FDS `methanol_pool_fire` | `scene_info` | `depth_images` | Total |
| --- | --- | --- | --- | --- | --- |
| Replica (17 scenes) | 209 GB | 211 GB | 1 MB | 274 MB | 420 GB |
| Matterport3D (25 scenes) | 1.39 TB | 1.32 TB | 4 MB | 424 MB | 2.71 TB |

The data are derived from the Replica and Matterport3D scene datasets and are distributed under their terms (non-commercial research use only); see [DATA_LICENSE.md](DATA_LICENSE.md). By downloading the data you agree to those terms.

| Archive | Contents |
| --- | --- |
| `<dataset>/fds/<task>/<scene>.tar` | FDS gas-density field of one scene (all source candidates), its chunk index and mesh range |
| `<dataset>/scene_info.tar.gz` | Valid positions, navigation graphs, position lookup tables, obstacle masks, minimum-gas-threshold and spawn-candidate caches |
| `<dataset>/depth_images.tar.gz` | Depth observation for every navigation node and heading |

`download_data.sh` downloads the selected archives in parallel, checks each one against the size and SHA-256 in `MANIFEST.json`, extracts it into `ODORSPACES_DATA` (default: the repository's `data/`) and deletes the archive. Interrupted downloads resume when the same command is run again.

```bash
export ODORSPACES_DATA=/path/to/odorspaces_data
./download_data.sh --dry-run                                  # list archives and total size
./download_data.sh --dataset replica -j 8                     # Replica only, 8 archives at a time
./download_data.sh --dataset mp3d --task propane_gas_leak     # one dataset and task
./download_data.sh --dataset replica --task propane_gas_leak --scenes apartment_0,room_0
```

Options: `--dataset replica,mp3d`, `--task propane_gas_leak,methanol_pool_fire`, `--parts fds,scene_info,depth_images`, `--scenes <list>`, `--dest <dir>`, `-j/--jobs <N>` (default 4), `--keep-archives`. Free space for the extracted data plus the archives being downloaded is needed (the largest archive is 120 GB).

Archives can also be fetched individually, e.g. `curl -O https://obj.umiacs.umd.edu/odorspaces/replica/scene_info.tar.gz`, and extracted with `tar -xf <archive> -C "$ODORSPACES_DATA"`.

### Scene meshes

Training and evaluation with `--habitat_sim off` (the default) use the cached depth images and do not need the scene meshes. The meshes (`<dataset>/scenes/`, used with `--habitat_sim on`) are shared on request under the terms of the original scene datasets. Email cyeonlee@umd.edu with the subject `[OdorSpaces Scene Data Request]` and include your name, institution and institutional email address, and:

- **Replica:** a statement that you agree to the [Replica Dataset Research Terms](https://github.com/facebookresearch/Replica-Dataset/blob/main/LICENSE).
- **Matterport3D:** the signed [Matterport3D Terms of Use](http://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf) form, and your consent that your name, email address and institution are shared with Matterport as these terms require.

We will reply with a download link.

This gives the layout the configs expect:

```text
<ODORSPACES_DATA>/<dataset>/
├── fds/<task>/
│   ├── <scene>.zarr.zip                 # one array per source candidate
│   ├── <scene>.zarr.zip.index.json/.npy # chunk locations inside the zip
│   └── <scene>_fds_mesh_range.npy
├── scene_info/<scene>/
│   ├── valid_positions.npy
│   ├── graph_0.5.pkl
│   ├── pos_to_index_0.5.pkl
│   ├── fds_obst_mask.npy
│   ├── spawn_candidate_cache.pkl
│   └── min_gas_threshold_cache_task_<task>_..._npos_<N>.pkl
├── depth_images/<scene>/depth_low_<node>_<heading>.npy
└── scenes/                              # on request, only needed with --habitat_sim on
    ├── <scene>/<scene>.ply
    ├── <scene>/<scene>.stage_config.json    (Replica)
    └── replica.scene_dataset_config.json    (Replica)
```

`<dataset>` is `replica` or `mp3d`; `<task>` is `propane_gas_leak` or `methanol_pool_fire`. Scene and source-candidate metadata are in `configs/fds/`.

## Environment setup

Tested on Linux (x86_64) with:

| Package | Version | From |
|---|---|---|
| Python | 3.9.23 | conda-forge |
| habitat-sim | 0.3.3, `withbullet headless` | conda, channel `aihabitat` |
| habitat-lab | commit `094d6be2f9d0` (= tag v0.3.3) | pip, git |
| torch | 2.8.0+cu128 | PyPI |
| numpy / scipy / numba / llvmlite | 1.26.4 / 1.13.1 / 0.60.0 / 0.43.0 | conda-forge |
| gym / zarr / numcodecs | 0.23.0 / 2.18.2 / 0.12.1 | PyPI |

All other pip pins are in `requirements.txt`.

1. Install Miniforge:
   ```bash
   curl -fsSL -o Miniforge3.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
   bash Miniforge3.sh -b -p $HOME/miniforge3
   source $HOME/miniforge3/etc/profile.d/conda.sh
   ```
2. Create the env with habitat-sim from conda:
   ```bash
   conda create -y -n odorspaces --override-channels -c conda-forge -c aihabitat \
     python=3.9 habitat-sim=0.3.3 withbullet headless numpy=1.26.4 scipy=1.13.1 numba=0.60.0 llvmlite=0.43.0 matplotlib=3.3.2
   conda activate odorspaces
   unset PYTHONPATH
   ```
3. Install the pip packages:
   ```bash
   git clone https://github.com/changyeon2/OdorSpaces.git
   cd OdorSpaces
   python -m pip install -r requirements.txt
   ```
4. Install habitat-lab at the pinned commit:
   ```bash
   python -m pip install -c requirements.txt \
     "habitat-lab @ git+https://github.com/facebookresearch/habitat-lab.git@094d6be2f9d057e4781a68ae792132895fd4d3d0#subdirectory=habitat-lab"
   ```

## Training

```bash
python run.py --run_type train \
  --exp_config configs/replica/propane_gas_leak/odorspaces.yaml \
  --habitat_sim off
```

Experiment configurations are in `configs/<dataset>/<task>/`: `odorspaces.yaml` for OdorSpaces and `drt_rl.yaml` for DRT-RL.

The YAML files contain the training seed and the three evaluation seeds used in our experiments. To run additional experiments, change `TRAINING_SEED` or `EVAL_SEEDS` in the YAML.

Use `--habitat_sim off` for cached depth observations or `--habitat_sim on` to render observations with Habitat-Sim (requires the [scene meshes](#scene-meshes)). This can also be set through `USE_HABITAT_SIM` in YAML.

Each training run creates a numbered `trial_<K>` directory containing checkpoints (`ckpt.<i>.pth`) and a copy of the YAML. Outputs are saved under `outputs/`; set `ODORSPACES_OUTPUT_ROOT` to use another directory. W&B logging defaults to `offline` and can be changed through `WANDB_MODE` in YAML.

## Evaluation

Evaluation runs all seeds in YAML `EVAL_SEEDS` and saves results separately for each seed. Use the checkpoint's training configuration and set `--trial_idx` to its trial number (default: `1`).

Evaluate a checkpoint on the test split:

```bash
python run.py --run_type eval \
  --exp_config configs/replica/propane_gas_leak/odorspaces.yaml \
  --checkpoint outputs/checkpoints/replica/propane_gas_leak/odorspaces/train_seed_573946629/trial_1/ckpt.80.pth \
  --trial_idx 1 --habitat_sim off --output_json
```

To select a checkpoint by validation SPL and evaluate it on test:

```bash
python run.py --run_type eval \
  --exp_config configs/replica/propane_gas_leak/odorspaces.yaml \
  --plot --trial_idx 1 --habitat_sim off --output_json
```

For each seed, `ckpt.10, ckpt.20, …` of the trial are evaluated on the validation split, and the checkpoint with the highest validation SPL is evaluated on test.

Evaluate a rule-based agent:

```bash
python run.py --run_type eval \
  --exp_config configs/replica/propane_gas_leak/baselines/max_aggregation.yaml \
  --agent_type chemotactic --habitat_sim off --output_json
```

Use `max_aggregation.yaml` or `mean_aggregation.yaml` to select max or mean gas aggregation. Rule-based agents are Biomimetic (`biomimetic`), Chemotactic (`chemotactic`), and Temporal Gradient (`temporal_gradient`); `random_walk` is also available. Add `--seed <integer>` to evaluate one seed, or `--get_gas_map` to save videos and trajectory plots.

Reported metrics: SPL, stop success rate (stopped at the source), ever-reached rate (visited the source node), final geodesic distance to the source, collisions, episode reward and length, and time to target. Time to target is averaged over successful episodes only and is `null` when no episode succeeded.

Checkpoints and evaluation results are organized as follows:

```text
outputs/checkpoints/<dataset>/<task>/<config>/train_seed_<N>/trial_<K>/
outputs/evaluation/<dataset>/<task>/<agent>/<config>/train_seed_<N>/trial_<K>/test_seed_<M>/   # PPO
outputs/evaluation/<dataset>/<task>/<agent>/<config>/test_seed_<M>/                            # rule-based
outputs/evaluation/<dataset>/<task>/trajectory_comparisons/test_seed_<M>/<split>/              # --get_gas_map
```

Each `test_seed_<M>/` folder holds `results/` (with `--output_json`), `plots/` (with `--plot`), `summary.json` (with `--plot --output_json`) and `videos/` (with `--get_gas_map`).

After all seeds in `EVAL_SEEDS` are evaluated, the mean ± sample standard deviation over the seeds is printed and saved to `final_result.json` next to the `test_seed_<M>/` folders, together with the per-seed results and, with `--plot`, the selected checkpoint for each seed.

Results can differ across GPU models. Reproduced numbers may therefore differ slightly from the paper; differences within the standard deviations reported in the paper are expected.

## Continuous-space version

[`continuous/`](continuous/README.md) runs the Replica tasks with a continuous robot pose and continuous actions, the FDS field interpolated at the gas inlet, and live depth rendering. It uses the same data and evaluation protocol, and includes FlashSAC learners, a rotating-arm inlet and a re-implementation of the paper method for comparison.

## Acknowledgements

Simulation and rendering use [Habitat-Sim and Habitat-Lab](https://github.com/facebookresearch/habitat-sim), the gas fields are simulated with the [Fire Dynamics Simulator (FDS)](https://pages.nist.gov/fds-smv/), and the 3D scenes come from [Replica](https://github.com/facebookresearch/Replica-Dataset) and [Matterport3D](https://niessner.github.io/Matterport/). The codebase is built in part on [SoundSpaces](https://github.com/facebookresearch/sound-spaces). We thank them for open-sourcing their code and data.

## Citation

```bibtex
@inproceedings{lee2026odorspaces,
  title = {OdorSpaces: Visual-Olfactory Embodied Navigation in 3D Environments},
  author = {Lee, Changyeon and Yu, Kelin and Wei, Zheng and Ni, Shuna and Gao, Ruohan},
  booktitle = {Conference on Robot Learning (CoRL)},
  year = {2026},
}
```

## License

OdorSpaces is CC-BY-4.0 licensed, as found in the [LICENSE](LICENSE) file.

The task datasets are considered data derived from the corresponding scene datasets.
- Matterport3D based task datasets are distributed with the [Matterport3D Terms of Use](http://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf).
- Replica based task datasets are under the [Replica license](https://github.com/facebookresearch/Replica-Dataset/blob/main/LICENSE).

See [DATA_LICENSE.md](DATA_LICENSE.md) for details.
