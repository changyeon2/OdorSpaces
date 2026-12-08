"""Precompute per-scene assets for the GPU simulator (run on a compute node).

For each Replica scene this writes `<out>/<scene>.npz` with
- nav: bool (nx, nz), navigable agent centres at RES metres, from the habitat
  navmesh (largest connected component); index [i, j] is x = x0 + (i+0.5)*RES,
  z = z0 + (j+0.5)*RES.
- floor_y, x0, z0, res.
- cand_ids: zarr keys of the candidates; src: (C, 3) source positions;
  target: (C, 2) source snapped to the nearest navigable cell (x, z).
- geo: float16 (C, nx, nz) geodesic distance to the target in metres (16-connected
  grid Dijkstra; 1e4 where unreachable).
- spawn_ij: int16 (M, 2) candidate spawn cells (every SPAWN_STRIDE cells).

Inputs (odorsim/paths.py): scene_info/<scene>/valid_positions.npy, the source candidates in configs/fds/replica.json,
and a habitat navmesh of the scene. The navmesh is taken from the scene data if it has one
(<scene>/habitat/mesh_aligned.navmesh in the original Replica layout, or <scene>/<scene>.navmesh); otherwise it is
computed from the scene mesh with habitat's default NavMeshSettings and saved to <ODORSPACES_CONTSIM>/navmesh/.

    python scripts/build_assets.py [--scenes apartment_0 ...] [--recompute_navmesh]
"""
import argparse
import json
import os

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from odorsim import paths

SI = paths.SCENE_INFO
RES = 0.05
SPAWN_STRIDE = 5  # 0.25 m
UNREACHABLE = 1e4


def navmesh_path(scene, recompute=False):
    """A navmesh file for the scene: shipped with the scene data, or computed once from the mesh."""
    if not recompute:
        for p in (f"{paths.SCENES}/{scene}/habitat/mesh_aligned.navmesh", f"{paths.SCENES}/{scene}/{scene}.navmesh",
                  f"{paths.NAVMESH}/{scene}.navmesh"):
            if os.path.exists(p):
                return p
    import habitat_sim

    out = f"{paths.NAVMESH}/{scene}.navmesh"
    os.makedirs(paths.NAVMESH, exist_ok=True)
    sc = habitat_sim.SimulatorConfiguration()
    sc.scene_dataset_config_file, sc.scene_id = paths.scene_stage(scene)
    sc.enable_physics = False
    sim = habitat_sim.Simulator(habitat_sim.Configuration(sc, [habitat_sim.agent.AgentConfiguration()]))
    settings = habitat_sim.NavMeshSettings()
    settings.set_defaults()
    assert sim.recompute_navmesh(sim.pathfinder, settings), f"{scene}: navmesh computation failed"
    sim.pathfinder.save_nav_mesh(out)
    sim.close()
    return out


def navigable_grid(scene, recompute=False):
    import habitat_sim

    pf = habitat_sim.nav.PathFinder()
    nm = navmesh_path(scene, recompute)
    assert pf.load_nav_mesh(nm), nm
    vp = np.load(f"{SI}/{scene}/valid_positions.npy")
    floor_y = float(np.median(vp[:, 1]))
    lo, hi = (np.array(b) for b in pf.get_bounds())
    x0, z0 = float(lo[0]), float(lo[2])
    nx = int(np.ceil((hi[0] - x0) / RES))
    nz = int(np.ceil((hi[2] - z0) / RES))
    xs = x0 + (np.arange(nx) + 0.5) * RES
    zs = z0 + (np.arange(nz) + 0.5) * RES
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    pts = np.stack([X.ravel(), np.full(X.size, floor_y), Z.ravel()], 1)
    nav = np.zeros(X.size, bool)
    for k, p in enumerate(pts):
        if pf.is_navigable(p, 0.5):
            nav[k] = True
    nav = nav.reshape(nx, nz)
    # keep the component that holds most valid positions
    lab, n = ndi.label(nav, structure=np.ones((3, 3)))
    vi = np.clip(((vp[:, 0] - x0) / RES).astype(int), 0, nx - 1)
    vj = np.clip(((vp[:, 2] - z0) / RES).astype(int), 0, nz - 1)
    counts = np.bincount(lab[vi, vj], minlength=n + 1)
    counts[0] = 0
    main = int(np.argmax(counts))
    frac_vp = float(np.mean(lab[vi, vj] == main))
    return nav & (lab == main), floor_y, x0, z0, frac_vp, pf


def grid_graph(nav):
    nx, nz = nav.shape
    idx = -np.ones(nav.shape, np.int64)
    cells = np.argwhere(nav)
    idx[nav] = np.arange(len(cells))
    rows, cols, w = [], [], []
    offs = [(1, 0), (0, 1), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)]
    for di, dj in offs:
        a = cells
        b = cells + np.array([di, dj])
        ok = (b[:, 0] >= 0) & (b[:, 0] < nx) & (b[:, 1] >= 0) & (b[:, 1] < nz)
        a, b = a[ok], b[ok]
        ok = nav[b[:, 0], b[:, 1]]
        if abs(di) + abs(dj) == 3:  # knight move: both cells it crosses must be free
            m1 = a + np.array([np.sign(di) * (abs(di) == 2), np.sign(dj) * (abs(dj) == 2)])
            m2 = a + np.array([np.sign(di), np.sign(dj)])
            for m in (m1, m2):
                inb = (m[:, 0] >= 0) & (m[:, 0] < nx) & (m[:, 1] >= 0) & (m[:, 1] < nz)
                ok &= inb & nav[np.clip(m[:, 0], 0, nx - 1), np.clip(m[:, 1], 0, nz - 1)]
        elif abs(di) + abs(dj) == 2:
            ok &= nav[a[:, 0] + di, a[:, 1]] & nav[a[:, 0], a[:, 1] + dj]
        a, b = a[ok], b[ok]
        rows.append(idx[a[:, 0], a[:, 1]])
        cols.append(idx[b[:, 0], b[:, 1]])
        w.append(np.full(len(a), RES * np.hypot(di, dj)))
    rows, cols, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
    g = sp.coo_matrix((w, (rows, cols)), shape=(len(cells), len(cells))).tocsr()
    return g, idx, cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=paths.ASSETS)
    ap.add_argument("--scenes", nargs="*")
    ap.add_argument("--recompute_navmesh", action="store_true", help="compute the navmesh even if the scene has one")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = {e["scene"]: e for e in json.load(open(paths.FDS_CONFIG))}
    for scene in a.scenes or sorted(cfg):
        nav, floor_y, x0, z0, frac_vp, pf = navigable_grid(scene, a.recompute_navmesh)
        g, idx, cells = grid_graph(nav)
        cands = cfg[scene]["candidates"]
        src = np.array([[c["odor_source_ground_truth_position"][k] for k in "xyz"] for c in cands])
        # snap each source to the nearest navigable cell
        si = (src[:, 0] - x0) / RES - 0.5
        sj = (src[:, 2] - z0) / RES - 0.5
        d2 = (cells[None, :, 0] - si[:, None]) ** 2 + (cells[None, :, 1] - sj[:, None]) ** 2
        tgt_cell = cells[np.argmin(d2, 1)]
        snap = np.sqrt(d2.min(1)) * RES
        target = np.stack([x0 + (tgt_cell[:, 0] + 0.5) * RES, z0 + (tgt_cell[:, 1] + 0.5) * RES], 1)
        dist = dijkstra(g, directed=False, indices=idx[tgt_cell[:, 0], tgt_cell[:, 1]])
        geo = np.full((len(cands),) + nav.shape, UNREACHABLE, np.float32)
        dist[~np.isfinite(dist)] = UNREACHABLE
        geo[:, cells[:, 0], cells[:, 1]] = dist
        spawn = cells[(cells[:, 0] % SPAWN_STRIDE == 0) & (cells[:, 1] % SPAWN_STRIDE == 0)]
        # spot-check geodesics against the habitat pathfinder
        import habitat_sim
        rng = np.random.default_rng(0)
        errs = []
        for c in rng.choice(len(cands), min(5, len(cands)), replace=False):
            for s in spawn[rng.choice(len(spawn), 5, replace=False)]:
                path = habitat_sim.ShortestPath()
                path.requested_start = np.array([x0 + (s[0] + 0.5) * RES, floor_y, z0 + (s[1] + 0.5) * RES])
                path.requested_end = np.array([target[c, 0], floor_y, target[c, 1]])
                if pf.find_path(path) and geo[c, s[0], s[1]] < UNREACHABLE:
                    errs.append(geo[c, s[0], s[1]] - path.geodesic_distance)
        errs = np.array(errs)
        np.savez_compressed(
            f"{a.out}/{scene}.npz", nav=nav, floor_y=floor_y, x0=x0, z0=z0, res=RES,
            cand_ids=np.array([str(c["odor_source_position_index"]) for c in cands]),
            src=src.astype(np.float32), target=target.astype(np.float32),
            geo=geo.astype(np.float16), spawn_ij=spawn.astype(np.int16),
        )
        print(f"{scene}: nav {nav.shape} free {nav.mean():.2f} valid_positions in main comp {frac_vp:.3f} "
              f"cands {len(cands)} snap max {snap.max():.2f} m, spawn {len(spawn)}, "
              f"geo-habitat err mean {errs.mean():+.3f} p95 |err| {np.percentile(np.abs(errs), 95):.3f} m (n={len(errs)})",
              flush=True)


if __name__ == "__main__":
    main()
