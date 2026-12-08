"""Where the continuous simulator finds its data.

Everything lives under ODORSPACES_DATA (default: <repo>/data), in the layout of the repository README
(download_data.sh), for the Replica dataset:

    <ODORSPACES_DATA>/replica/fds/<task>/<scene>.zarr.zip, <scene>_fds_mesh_range.npy
    <ODORSPACES_DATA>/replica/scene_info/<scene>/...        (graph, spawn and start-time caches, obstacle mask)
    <ODORSPACES_DATA>/replica/scenes/...                    (meshes, on request; needed for depth rendering)

Files that the continuous simulator derives from these go to ODORSPACES_CONTSIM (default:
<ODORSPACES_DATA>/replica/contsim):

    assets/<scene>.npz            scripts/build_assets.py: 5 cm navigable grid, geodesics to every source, spawns
    navmesh/<scene>.navmesh       scripts/build_assets.py, only if the scene data has no navmesh
    depth_meshes/...              scripts/decimate_replica.py: decimated meshes for fast depth rendering

Set the variables before importing odorsim; the paths are read once at import.
"""
import os

CONT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # <repo>/continuous
REPO_ROOT = os.path.dirname(CONT_ROOT)
DATASET = "replica"

DATA = os.path.abspath(os.path.expanduser(os.environ.get("ODORSPACES_DATA") or os.path.join(REPO_ROOT, "data")))
DATASET_DIR = os.path.join(DATA, DATASET)
SCENE_INFO = os.path.join(DATASET_DIR, "scene_info")
SCENES = os.path.join(DATASET_DIR, "scenes")
FDS_CONFIG = os.path.join(REPO_ROOT, "configs", "fds", f"{DATASET}.json")  # source candidates per scene

CONTSIM = os.path.abspath(os.path.expanduser(os.environ.get("ODORSPACES_CONTSIM") or os.path.join(DATASET_DIR, "contsim")))
ASSETS = os.path.join(CONTSIM, "assets")
NAVMESH = os.path.join(CONTSIM, "navmesh")
DEPTH_MESHES = os.path.join(CONTSIM, "depth_meshes")


def fds_dir(task):
    """FDS recordings of one task: <scene>.zarr.zip and <scene>_fds_mesh_range.npy."""
    return os.path.join(DATASET_DIR, "fds", task)


def scene_info_dir(scene):
    return os.path.join(SCENE_INFO, scene)


def obst_mask(scene):
    """The FDS obstacle mask. The released layout has it in scene_info/<scene>/; older copies keep it in
    scene_info/<scene>/propane_gas_leak/. Both tasks use the same mask, as env.py does."""
    d = scene_info_dir(scene)
    for p in (os.path.join(d, "fds_obst_mask.npy"), os.path.join(d, "propane_gas_leak", "fds_obst_mask.npy")):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no fds_obst_mask.npy in {d} (is ODORSPACES_DATA set?)")


def scene_stage(scene, root=SCENES):
    """(scene dataset config, stage config) of a scene for habitat-sim. Accepts the released layout
    (<root>/<scene>/<scene>.stage_config.json) and the original Replica layout
    (<root>/<scene>/habitat/replica_stage.stage_config.json), as written by scripts/decimate_replica.py."""
    for stage in (os.path.join(root, scene, f"{scene}.stage_config.json"),
                  os.path.join(root, scene, "habitat", "replica_stage.stage_config.json")):
        if os.path.exists(stage):
            return os.path.join(root, f"{DATASET}.scene_dataset_config.json"), stage
    raise FileNotFoundError(f"no stage config for {scene} under {root}")
