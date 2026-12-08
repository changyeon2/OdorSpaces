"""Build data/paper_episodes.json: the paper's val and test episodes for its 3 eval seeds, with fixed spawns.

The episode lists (scene, source candidate, spawn distance) come from the original code's eval summaries of the
reproduction (`ppo_val_selected_test_seed_<seed>_summary.json`: val per-episode stats, identical for every
checkpoint, and test per-episode stats). As in the original evaluation, the spawn is a node of the 0.5 m graph at
exactly that graph distance from the source with a valid start time, drawn uniformly, with a heading drawn from
4; the start time is the node's threshold frame (odorsim/paper_graph.py). The original's random draws are not
recorded, so they are drawn here once with a fixed seed and shared by every method.

    python scripts/build_paper_episodes.py --summaries <dir with the 3 summary jsons> --out data/paper_episodes.json
    python scripts/build_paper_episodes.py --task methanol_pool_fire --summaries <dir> --out data/paper_episodes_methanol_pool_fire.json
"""
import argparse
import glob
import json
import os
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from odorsim.gas_pool import FRAME_DT  # noqa: E402
from odorsim.paper_graph import STEP, SceneGraph  # noqa: E402
from odorsim.tasks import DEFAULT, TASKS  # noqa: E402
from odorsim.vec_env import SPLITS, SceneAssets  # noqa: E402


def episodes(stats):
    out = []
    for key, e in stats.items():
        scene, cand = key.rsplit("_", 1)
        out.append((scene, cand, float(e["spawn_dist"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=DEFAULT, choices=sorted(TASKS))
    ap.add_argument("--summaries", required=True)
    ap.add_argument("--out", default="data/paper_episodes.json")
    a = ap.parse_args()
    graphs, assets = {}, {}
    res = {"seeds": {}}
    for f in sorted(glob.glob(os.path.join(a.summaries, "*_summary.json"))):
        s = json.load(open(f))
        seed = str(s["test_seed"])
        val = next(iter(s["validation_result_by_step"].values()))["per_episode_stats"]
        res["seeds"][seed] = {}
        for split, stats in (("val", val), ("test", s["test_result"]["per_episode_stats"])):
            eps = []
            for scene, cand, d in episodes(stats):
                assert scene in SPLITS[split], (scene, split)
                if scene not in graphs:
                    graphs[scene], assets[scene] = SceneGraph(scene, a.task), SceneAssets(scene)
                g, A = graphs[scene], assets[scene]
                c = A.cand_ids.index(cand)
                k = int(round(d / STEP))
                nodes = g.bucket(cand, k)
                # the node must be on our rasterised navmesh with a finite geodesic (checked, not assumed)
                ii = np.floor((g.pos[nodes, 0] - A.x0) / A.res).astype(int)
                jj = np.floor((g.pos[nodes, 2] - A.z0) / A.res).astype(int)
                inb = (ii >= 0) & (ii < A.nav.shape[0]) & (jj >= 0) & (jj < A.nav.shape[1])
                ok = np.zeros(len(nodes), bool)
                ok[inb] = A.nav[ii[inb], jj[inb]] & (A.geo[c][ii[inb], jj[inb]] < 1e3)
                assert ok.any(), (seed, split, scene, cand, d, len(nodes))
                r = np.random.default_rng(int(seed) * 100003 + zlib.crc32(f"{split}/{scene}/{cand}".encode()))
                n = int(r.choice(nodes[ok]))
                tgt = g.cand[cand]["target"]
                eps.append(dict(scene=scene, cand=cand, spawn_dist=d, node=n, xz=[float(g.pos[n, 0]), float(g.pos[n, 2])],
                                yaw_k=int(r.integers(4)), t0=float(g.cand[cand]["hit"][n] * FRAME_DT),
                                src_offset=float(np.hypot(*(g.pos[tgt, [0, 2]] - A.src[c][[0, 2]]))),
                                dropped_nodes=int((~ok).sum())))
            assert len(eps) == 40, (seed, split, len(eps))
            res["seeds"][seed][split] = eps
    res["task"] = a.task
    res["source"] = (f"OdorSpaces Replica {a.task} val / test episodes of the paper's eval seeds (original code's eval "
                     "summaries); spawns on the original 0.5 m graph, drawn once by scripts/build_paper_episodes.py")
    json.dump(res, open(a.out, "w"), indent=1)
    allv = [e for s in res["seeds"].values() for sp in s.values() for e in sp]
    print(f"{len(allv)} episodes; max source offset graph vs assets {max(e['src_offset'] for e in allv):.3f} m; "
          f"spawn nodes dropped (off our navmesh) {sum(e['dropped_nodes'] for e in allv)}; "
          f"t0 range {min(e['t0'] for e in allv):.2f}-{max(e['t0'] for e in allv):.2f} s")


if __name__ == "__main__":
    main()
