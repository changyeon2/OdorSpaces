"""Habitat-sim depth rendering for stage B, one worker process per scene.

Each worker owns a habitat Simulator for its scene and renders the envs currently in it. The
simulator holds `agents_per_sim` agents with one depth sensor each, so one
get_sensor_observations call draws a batch of views before reading any back (one GPU sync
per batch instead of per image).
Poses go in and uint8 depth images (0-255 = 0-max_depth metres) come out through shared
memory, so the trainer can start a render, run its gradient updates, then collect.
Camera as in OdorSpaces: forward-facing, no pitch, hfov 90, `cam_height` above the floor.
By default the meshes are the 300k-face decimated copies (scripts/decimate_replica.py): depth
differs from the full meshes by ~1 mm on average and renders ~4x faster.
"""
import math
import multiprocessing as mp
from multiprocessing import shared_memory

import numpy as np

from odorsim import paths

REPLICA = paths.SCENES  # full meshes (<ODORSPACES_DATA>/replica/scenes)
REPLICA_DECIMATED = paths.DEPTH_MESHES  # scripts/decimate_replica.py


def make_sim(scene, res, hfov, cam_height, gpu=0, n_agents=1, root=REPLICA):
    import habitat_sim
    sc = habitat_sim.SimulatorConfiguration()
    sc.scene_dataset_config_file, sc.scene_id = paths.scene_stage(scene, root)
    sc.gpu_device_id = gpu
    sc.enable_physics = False
    sc.load_semantic_mesh = False
    spec = habitat_sim.CameraSensorSpec()
    spec.uuid, spec.sensor_type = "depth", habitat_sim.SensorType.DEPTH
    spec.resolution = [res, res]
    spec.hfov = hfov
    spec.position = [0.0, cam_height, 0.0]
    agents = [habitat_sim.agent.AgentConfiguration(sensor_specifications=[spec]) for _ in range(n_agents)]
    return habitat_sim.Simulator(habitat_sim.Configuration(sc, agents))


def _worker(scene, floor_y, res, hfov, cam_height, max_depth, gpu, n, pose_name, out_name, conn, n_agents, root):
    import magnum as mn
    sim = make_sim(scene, res, hfov, cam_height, gpu, n_agents, root)
    nodes = [sim.get_agent(i).scene_node for i in range(n_agents)]
    shm_p, shm_o = shared_memory.SharedMemory(name=pose_name), shared_memory.SharedMemory(name=out_name)
    pose = np.ndarray((n, 3), np.float32, buffer=shm_p.buf)
    out = np.ndarray((n, res, res), np.uint8, buffer=shm_o.buf)
    up = mn.Vector3(0, 1, 0)
    scale = 255.0 / max_depth
    conn.send("ready")
    while True:
        ids = conn.recv()
        if ids is None:
            break
        for b in range(0, len(ids), n_agents):
            chunk = ids[b:b + n_agents]
            for node, k in zip(nodes, chunk):
                x, z, yaw = pose[k]
                node.translation = mn.Vector3(float(x), floor_y, float(z))
                # habitat looks along -z; heading (cos yaw, sin yaw) in (x, z) is a rotation of -yaw - pi/2 about +y
                node.rotation = mn.Quaternion.rotation(mn.Rad(-float(yaw) - math.pi / 2), up)
            obs = sim.get_sensor_observations(agent_ids=list(range(len(chunk))))
            for i, k in enumerate(chunk):
                out[k] = np.clip(obs[i]["depth"] * scale + 0.5, 0, 255).astype(np.uint8)
        conn.send(len(ids))
    sim.close()
    shm_p.close()
    shm_o.close()


class DepthRenderer:
    def __init__(self, scenes, floor_y, num_envs, res=64, hfov=90.0, cam_height=0.5, max_depth=10.0, gpu=0, agents_per_sim=64,
                 root=None):
        """scenes: list of scene names; floor_y: dict scene -> floor height (habitat y)."""
        self.scenes, self.n, self.res, self.max_depth = list(scenes), num_envs, res, max_depth
        self.shm_p = shared_memory.SharedMemory(create=True, size=num_envs * 3 * 4)
        self.shm_o = shared_memory.SharedMemory(create=True, size=num_envs * res * res)
        self.pose = np.ndarray((num_envs, 3), np.float32, buffer=self.shm_p.buf)
        self.out = np.ndarray((num_envs, res, res), np.uint8, buffer=self.shm_o.buf)
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for s in self.scenes:
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(s, float(floor_y[s]), res, hfov, cam_height, max_depth, gpu, num_envs,
                                                  self.shm_p.name, self.shm_o.name, b, agents_per_sim, root or REPLICA_DECIMATED),
                            daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        for s, c, p in zip(self.scenes, self.conns, self.procs):
            if not c.poll(600):
                raise RuntimeError(f"depth worker for {s} did not start (exit code {p.exitcode})")
            assert c.recv() == "ready"
        self.pending = []

    def start(self, scene_idx, pos, yaw):
        """scene_idx (N,) int index into `scenes`, pos (N, 2) habitat x/z, yaw (N,). Non-blocking."""
        assert not self.pending
        self.pose[:, :2] = pos
        self.pose[:, 2] = yaw
        for w, c in enumerate(self.conns):
            ids = np.flatnonzero(scene_idx == w)
            if len(ids):
                c.send(ids)
                self.pending.append(c)

    def wait(self):
        for c in self.pending:
            c.recv()
        self.pending = []
        return self.out

    def close(self):
        for c in self.conns:
            try:
                c.send(None)
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=10)
        self.shm_p.close()
        self.shm_o.close()
        self.shm_p.unlink()
        self.shm_o.unlink()
