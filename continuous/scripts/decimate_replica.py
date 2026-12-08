"""Decimated copies of the Replica meshes for stage B depth rendering (render time scales with triangles).

    python scripts/decimate_replica.py [--faces 300000] [--check] [--scenes apartment_0 ...]

Reads the full meshes from <ODORSPACES_DATA>/replica/scenes (the released layout, <scene>/<scene>.ply, or the
original Replica layout, <scene>/mesh_aligned.ply) and writes <ODORSPACES_CONTSIM>/depth_meshes/<scene>/mesh_aligned.ply
(quadric decimation, positions only) and <scene>/habitat/replica_stage.stage_config.json (the source stage config with
the decimated mesh as render asset), plus the dataset config. Needs pymeshlab and trimesh.
--check renders the same poses from the original and the decimated stage and reports the depth error.
"""
import argparse
import json
import os
import shutil
import time

import numpy as np

from odorsim import paths
from odorsim.vec_env import SPLITS, SceneAssets

SRC = paths.SCENES
OUT = paths.DEPTH_MESHES


def save_f32(v, f, path):
    """habitat's ply importer needs float32 positions (pymeshlab writes doubles)."""
    import trimesh
    trimesh.Trimesh(np.asarray(v, np.float32), np.asarray(f, np.int64), process=False).export(path)


def decimate(scene, faces):
    import pymeshlab
    ms = pymeshlab.MeshSet()
    _, src_stage = paths.scene_stage(scene, SRC)
    ply = f"{SRC}/{scene}/{scene}.ply"
    ms.load_new_mesh(ply if os.path.exists(ply) else f"{SRC}/{scene}/mesh_aligned.ply")
    n0 = ms.current_mesh().face_number()
    if n0 > faces:
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=faces, preservenormal=True, preservetopology=False,
                                                    planarquadric=True)
    os.makedirs(f"{OUT}/{scene}/habitat", exist_ok=True)
    m = ms.current_mesh()
    save_f32(m.vertex_matrix(), m.face_matrix(), f"{OUT}/{scene}/mesh_aligned.ply")
    stage = json.load(open(src_stage))  # keep the source's orientation and other stage attributes
    stage["render_asset"] = "../mesh_aligned.ply"
    for k in ("nav_asset", "collision_asset", "semantic_asset", "semantic_descriptor_filename"):  # depth only
        stage.pop(k, None)
    json.dump(stage, open(f"{OUT}/{scene}/habitat/replica_stage.stage_config.json", "w"), indent=2)
    return n0, ms.current_mesh().face_number()


def check(scene, n=256):
    from odorsim import depth
    A = SceneAssets(scene)
    rng = np.random.default_rng(0)
    ij = A.spawn_ij[rng.integers(len(A.spawn_ij), size=n)]
    pose = np.stack([A.x0 + (ij[:, 0] + 0.5) * A.res, A.z0 + (ij[:, 1] + 0.5) * A.res, rng.uniform(0, 6.28, n)], 1)
    imgs, rates = [], []
    for root in (SRC, OUT):
        r = depth.DepthRenderer([scene], {scene: A.floor_y}, n, res=64, root=root)
        sc = np.zeros(n, int)
        r.start(sc, pose[:, :2], pose[:, 2])
        r.wait()
        t = time.time()
        r.start(sc, pose[:, :2], pose[:, 2])
        imgs.append(r.wait().astype(np.float32) * 10 / 255)
        rates.append(n / (time.time() - t))
        r.close()
    err = np.abs(imgs[0] - imgs[1])
    return dict(mae_m=float(err.mean()), p99_m=float(np.percentile(err, 99)), frac_gt_10cm=float((err > 0.1).mean()),
                renders_per_s_orig=rates[0], renders_per_s_dec=rates[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", type=int, default=300_000)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--to_f32", action="store_true", help="rewrite existing outputs with float32 positions")
    ap.add_argument("--scenes", nargs="*", help="default: every scene of the train / val / test splits")
    a = ap.parse_args()
    scenes = a.scenes or SPLITS["train"] + SPLITS["val"] + SPLITS["test"]
    if a.to_f32:
        import trimesh
        for s in scenes:
            m = trimesh.load(f"{OUT}/{s}/mesh_aligned.ply", process=False)
            save_f32(m.vertices, m.faces, f"{OUT}/{s}/mesh_aligned.ply")
            print(s, len(m.faces), flush=True)
    elif not a.check:
        os.makedirs(OUT, exist_ok=True)
        shutil.copy(paths.scene_stage(SPLITS["train"][0], SRC)[0], OUT)
        for s in scenes:
            t = time.time()
            n0, n1 = decimate(s, a.faces)
            print(f"{s}: {n0} -> {n1} faces ({time.time() - t:.0f}s)", flush=True)
    else:
        for s in scenes:
            print(s, json.dumps({k: round(v, 3) for k, v in check(s).items()}), flush=True)


if __name__ == "__main__":
    main()
