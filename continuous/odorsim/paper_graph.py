"""The original OdorSpaces 0.5 m navigation graph and its spawn / start-time caches (scene_info/<scene>/).

- valid_positions.npy: (M, 3) node positions (habitat world, metres); graph_0.5.pkl: networkx graph, 4-connected
  axis-aligned edges of 0.5 m.
- spawn_candidate_cache.pkl: per candidate (key = the source's node index, the same string as our cand_ids), the
  target node and the nodes at each exact graph distance (in 0.5 m steps).
- min_gas_threshold_cache_*.pkl: per candidate, the first frame (0.25 s) at which the raw gas at each node reaches
  the task's START_GAS_THRESHOLD at any of its sensing heights (the paper's USE_MIN_GAS_THRESHOLD; odorsim/tasks.py).

Heading k means yaw = k * 90 deg, direction (cos, sin) in (x, z), as in the envs: k = 0 +x, 1 +z, 2 -x, 3 -z.
"""
import os
import pickle

import numpy as np

from odorsim import paths
from odorsim.tasks import DEFAULT, TASKS, hit_cache

SCENE_INFO = paths.SCENE_INFO
STEP = 0.5
TIME_LIMIT = 2401  # FDS frames; the latest valid start is TIME_LIMIT - the task's frames sensed per action


class SceneGraph:
    def __init__(self, scene, task=DEFAULT, root=SCENE_INFO):
        d = os.path.join(root, scene)
        self.pos = np.load(os.path.join(d, "valid_positions.npy")).astype(np.float32)
        M = len(self.pos)
        g = pickle.load(open(os.path.join(d, "graph_0.5.pkl"), "rb"))
        self.nbr = np.full((M, 4), -1, np.int64)
        for a, b in g.edges():
            for u, v in ((a, b), (b, a)):
                dx, dz = self.pos[v, 0] - self.pos[u, 0], self.pos[v, 2] - self.pos[u, 2]
                if abs(dz) < 1e-3 and abs(abs(dx) - STEP) < 1e-3:
                    k = 0 if dx > 0 else 2
                elif abs(dx) < 1e-3 and abs(abs(dz) - STEP) < 1e-3:
                    k = 1 if dz > 0 else 3
                else:
                    raise ValueError(f"{scene}: edge {u}-{v} is not an axis-aligned 0.5 m step")
                self.nbr[u, k] = v
        spawn = pickle.load(open(os.path.join(d, "spawn_candidate_cache.pkl"), "rb"))["data"]
        hits = pickle.load(open(os.path.join(d, hit_cache(task, M)), "rb"))["data"]
        wait = TASKS[task]["wait"]
        self.cand = {}
        for c, s in spawn.items():
            dist = np.full(M, -1, np.int64)  # graph distance to the target in 0.5 m steps (-1: unreachable)
            for k, idx in s["distance_to_indices"].items():
                dist[idx] = int(k)
            hit = np.asarray(hits[c]["hit_times"], np.int64)
            # hit = 1 + argmax(reached) is also 1 when the threshold is never reached (the original raises then),
            # so frame 1 is treated as "never"; the release starts at t = 0, so no spawn node is reached at frame 1
            ok = (hit >= 2) & (hit <= TIME_LIMIT - wait)
            self.cand[str(c)] = dict(target=int(s["target_idx"]), dist=dist, hit=np.where(ok, hit, -1),
                                     max_k=int(round(s["max_reachable_distance"] / STEP)))

    def bucket(self, cand, k):
        """Nodes at exactly k graph steps from the target whose start time is valid."""
        c = self.cand[cand]
        return np.flatnonzero((c["dist"] == k) & (c["hit"] >= 0))
