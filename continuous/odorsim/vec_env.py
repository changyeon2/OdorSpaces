"""Batched continuous gas-source navigation on the GPU (stage A: no rendering).

The agent is a unicycle on the habitat navmesh (rasterised at 5 cm). Gas is read
from the interpolated FDS field along the true trajectory. Instead of a depth
image it gets a 2D range scan of the navmesh. Everything is a torch tensor with
a leading env dimension.

Action in [-1, 1]^A: forward speed, turn rate, [sensor height,] declare.
Declaring within `success_radius` (geodesic) of the source ends the episode as a
success; a false declaration costs a penalty and also ends the episode (`declare_ends`, the
paper's rule; with declare_ends=False the episode goes on, as in the component studies).
"""
import json
import math
import zlib
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from odorsim import paths
from odorsim.curriculum import BIN_EDGES, CellCurriculum, LevelCurriculum
from odorsim.gas_pool import GasPool, CandidateLoader, FRAME_DT
from odorsim.tasks import DEFAULT, TASKS

ASSETS = paths.ASSETS  # scripts/build_assets.py
SPLITS = {  # same split as the OdorSpaces Replica configs (both tasks)
    "train": ["frl_apartment_3", "office_4", "frl_apartment_2", "hotel_0", "frl_apartment_0",
              "room_0", "frl_apartment_1", "office_0", "apartment_0"],
    "val": ["apartment_2", "frl_apartment_5", "office_3", "room_2"],
    "test": ["apartment_1", "frl_apartment_4", "office_2", "room_1"],
}
SENSORS = ("single_active", "single_fixed", "array", "vertical", "lr4", "lr_active", "plus_active", "arm_active")
# Sensor layouts (results/README Section 11, minimal sensor sets): horizontal inlet offsets in the agent frame
# (forward, left; `array_offset` m apart) x heights. Fixed-height layouts read at the task's array_heights; "active"
# layouts read at the commanded inlet height h (an extra action), like single_active.
#   array        v1's array: centre, front, right, left, back x 4 heights (20 inlets)
#   vertical     centre x 4 heights (4)          lr4          left + right x 4 heights (8)
#   lr_active    left + right at height h (2)    plus_active  the array's 5 inlets at height h (5)
#   arm_active   one inlet at height h on a horizontal arm of radius `arm_radius` that turns about the robot's
#                vertical axis: the arm angle phi (agent frame, 0 = ahead, + = left) is a second extra action (an
#                absolute target in [-pi, pi], reached along the shorter arc within one step; the inlet samples along
#                the way). Action: forward, turn, height, arm angle, declare.
ACTIVE = ("single_active", "lr_active", "plus_active", "arm_active")
ARM = ("arm_active",)
FIXED_HEIGHTS = ("array", "vertical", "lr4")


def sensor_layout(sensor, o):
    plus = [[0, 0], [o, 0], [0, -o], [0, o], [-o, 0]]
    return {"array": plus, "plus_active": plus, "lr4": [[0, -o], [0, o]], "lr_active": [[0, -o], [0, o]]}.get(
        sensor, [[0, 0]])


def heldout_source(scene, cand_id, frac):
    """Diagnostic source split inside the train scenes (D1, results/README): a fixed `frac` of each scene's source
    candidates, chosen by a hash of (scene, candidate id) so every run and evaluation agrees."""
    return zlib.crc32(f"{scene}/{cand_id}".encode()) % 1000 < round(frac * 1000)


@dataclass
class EnvConfig:
    task: str = DEFAULT  # odorsim/tasks.py; build with EnvConfig(**tasks.env_kwargs(task), ...) for its settings
    sensor: str = "single_active"
    num_envs: int = 1024
    num_slots: int = 16
    dt: float = 1.0
    substeps: int = 4
    v_max: float = 0.3
    w_max: float = 1.0
    h_min: float = 0.1
    h_max: float = 1.5
    h_fixed: float = 0.5
    array_offset: float = 0.5
    arm_radius: float = 0.5  # arm_active: inlet distance from the robot's axis (m)
    lock_dims: tuple = ()  # ablations: these action dims are held at 0 (e.g. (3,) arm straight ahead, (2,) mid height)
    array_heights: tuple = (0.1, 0.5, 1.0, 1.5)
    max_steps: int = 200
    run_to_end: bool = False  # evaluation: end episodes when the gas recording ends instead of after max_steps
    declare_ends: bool = True  # the paper's stop rule: a false declaration ends the episode (as a failure)
    success_radius: float = 0.5
    spawn_min: float = 1.0
    spawn_max: float = 9.0
    start_threshold: float = 0.05  # kg/m^3 at the spawn point, as START_GAS_THRESHOLD
    start_mode: str = "threshold"  # "threshold": start when gas reaches the spawn; "random": uniform in start_window
    start_window: tuple = (60.0, 400.0)
    time_stride: int = 1  # keep every k-th 0.25 s gas frame (GPU memory per slot / k)
    spawn_mode: str = "linear"  # linear | uniform (set by the trainer's spawn_range), cell, level (odorsim/curriculum.py)
    cell_uniform_frac: float = 0.5
    level_uniform_frac: float = 0.25
    mirror: bool = False  # per-episode reflection of the world (handedness flip)
    gain_range: tuple = (1.0, 1.0)  # per-episode multiplicative sensor gain
    hist_len: int = 8
    map_size: int = 64
    map_res: float = 0.5
    crop: int = 11
    coarse_crop: int = 0  # E2: a second egocentric crop of the gas map, coarse_res m per cell (0 = off), appended last
    coarse_res: float = 2.0
    mem_traces: bool = False  # memory traces of the inlet reading (_traces), appended after the coarse crop
    mem_map: bool = False  # 3 more gas-map channels (std, recency, mean minus background; _ego_map_plus), appended last
    num_rays: int = 32
    ray_max: float = 4.0
    gas_scale_ppm: float = 100.0
    nz: int = 9
    r_progress: float = 1.0
    r_time: float = -0.01
    r_collision: float = -0.05
    r_success: float = 10.0
    r_success_time: float = 5.0
    r_false_declare: float = -1.0


TAUS = (4.0, 16.0, 64.0, 256.0)  # mem_traces time constants (steps)
TRACE_DIM = 3 * len(TAUS) + 5


def gas_feature(ppm, scale):
    return torch.log1p(ppm / scale) / 4.0


class SceneAssets:
    def __init__(self, scene):
        z = np.load(f"{ASSETS}/{scene}.npz")
        self.scene = scene
        self.nav = z["nav"]
        self.floor_y, self.x0, self.z0, self.res = (float(z[k]) for k in ("floor_y", "x0", "z0", "res"))
        self.cand_ids = [str(c) for c in z["cand_ids"]]
        self.src, self.target = z["src"], z["target"]
        self.geo = z["geo"]
        self.spawn_ij = z["spawn_ij"].astype(np.int64)


class VecOdorEnv:
    def __init__(self, cfg: EnvConfig, scenes, device, seed=0, loader_workers=4):
        assert cfg.sensor in SENSORS
        self.cfg, self.device = cfg, device
        self.N = cfg.num_envs
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.assets = {s: SceneAssets(s) for s in scenes}
        self.scenes = list(scenes)
        self.NX = max(a.nav.shape[0] for a in self.assets.values())
        self.NZ = max(a.nav.shape[1] for a in self.assets.values())
        self.max_spawn = max(len(a.spawn_ij) for a in self.assets.values())
        P = cfg.num_slots
        tk = TASKS[cfg.task]
        assert cfg.start_threshold == tk["threshold"] and cfg.nz == tk["env"]["nz"], "use EnvConfig(**env_kwargs(task))"
        self.pool = GasPool(P, (66, 75), cfg.nz, 2401, device, gas_type=tk["gas"], time_stride=cfg.time_stride)
        self.loader = CandidateLoader(cfg.nz, cfg.start_threshold, hit_layers=tk["hit_layers"], workers=loader_workers,
                                      time_stride=cfg.time_stride, task=cfg.task)
        self.src_index = {}  # (scene, cand) -> global source id, for curriculum statistics
        for s in self.scenes:
            for c in range(len(self.assets[s].cand_ids)):
                self.src_index[(s, c)] = len(self.src_index)
        self.edges = torch.tensor(BIN_EDGES, device=device)
        self.slot_sid = torch.zeros(P, dtype=torch.long, device=device)
        self.slot_bin_ok = torch.zeros((P, len(BIN_EDGES) - 1), dtype=torch.bool, device=device)
        self.curriculum = None
        if cfg.spawn_mode == "cell":
            self.curriculum = CellCurriculum(len(self.src_index), device, uniform_frac=cfg.cell_uniform_frac)
        elif cfg.spawn_mode == "level":
            self.curriculum = LevelCurriculum(cfg.num_envs, device, uniform_frac=cfg.level_uniform_frac, seed=seed)
        d = device
        self.slot_nav = torch.zeros((P, self.NX, self.NZ), dtype=torch.bool, device=d)
        self.slot_geo = torch.full((P, self.NX, self.NZ), 1e4, dtype=torch.float16, device=d)
        self.slot_origin = torch.zeros((P, 3), device=d)  # x0, z0, floor_y
        self.slot_target = torch.zeros((P, 2), device=d)
        self.slot_src = torch.zeros((P, 3), device=d)
        self.slot_spawn = torch.zeros((P, self.max_spawn, 2), dtype=torch.long, device=d)
        self.slot_spawn_geo = torch.full((P, self.max_spawn), 1e4, device=d)
        self.slot_spawn_t0 = torch.full((P, self.max_spawn), -1.0, device=d)
        self.slot_key = [None] * P

        # sensor layout: horizontal offsets (agent frame: forward, left) x heights
        self.horiz = torch.tensor(sensor_layout(cfg.sensor, cfg.array_offset), dtype=torch.float32, device=d)
        self.heights = torch.tensor(cfg.array_heights if cfg.sensor in FIXED_HEIGHTS else [cfg.h_fixed], device=d)
        self.SH, self.SV = len(self.horiz), len(self.heights)
        self.S = self.SH * self.SV
        self.is_arm = cfg.sensor in ARM
        self.act_dim = (5 if self.is_arm else 4) if cfg.sensor in ACTIVE else 3
        self.token_dim = self.S * cfg.substeps + 4 + (2 if self.is_arm else 0)  # arm_active: + cos / sin of the arm
        self.priv_dim = 6
        self.taus = torch.tensor(TAUS, device=d)
        self._alloc_state()
        self.extra_dim = (3 * cfg.coarse_crop ** 2 + (TRACE_DIM if cfg.mem_traces else 0)
                          + (3 * cfg.crop ** 2 if cfg.mem_map else 0))  # observation entries after the stage A layout
        self.obs_dim = self._observe().shape[1]

    # ------------------------------------------------------------------ slots
    def load_slots(self, keys, slots=None):
        """keys: list of (scene, cand_index). Loads them into `slots` (default 0..len-1)."""
        slots = list(range(len(keys))) if slots is None else list(slots)
        futures = [self.loader.submit(s, self.assets[s].cand_ids[c], self.assets[s].src[c].tolist()) for s, c in keys]
        for p, (s, c), fut in zip(slots, keys, futures):
            self._set_slot(p, s, c, fut.result())

    def prefetch(self, keys):
        return [(k, self.loader.submit(k[0], self.assets[k[0]].cand_ids[k[1]], self.assets[k[0]].src[k[1]].tolist()))
                for k in keys]

    def install(self, prefetched, slots):
        for p, ((s, c), fut) in zip(slots, prefetched):
            self._set_slot(p, s, c, fut.result())

    def _set_slot(self, p, scene, c, cand):
        a = self.assets[scene]
        d = self.device
        self.pool.set_slot(p, cand)
        nx, nz = a.nav.shape
        self.slot_nav[p] = False
        self.slot_nav[p, :nx, :nz] = torch.from_numpy(a.nav).to(d)
        self.slot_geo[p] = 1e4
        self.slot_geo[p, :nx, :nz] = torch.from_numpy(a.geo[c]).to(d)
        self.slot_origin[p] = torch.tensor([a.x0, a.z0, a.floor_y], device=d)
        self.slot_target[p] = torch.from_numpy(a.target[c]).to(d)
        self.slot_src[p] = torch.from_numpy(a.src[c]).to(d)
        ij = a.spawn_ij
        m = len(ij)
        self.slot_spawn[p] = 0
        self.slot_spawn[p, :m] = torch.from_numpy(ij).to(d)
        self.slot_spawn_geo[p] = 1e4
        self.slot_spawn_geo[p, :m] = torch.from_numpy(a.geo[c][ij[:, 0], ij[:, 1]].astype(np.float32)).to(d)
        # start time: first frame the gas reaches the threshold in the spawn's FDS column
        x = a.x0 + (ij[:, 0] + 0.5) * a.res
        z = a.z0 + (ij[:, 1] + 0.5) * a.res
        mr, h = cand["mesh_range"], cand["h"]
        fi = np.clip(((x - mr[0]) / h[0]).astype(int), 0, cand["first_hit"].shape[0] - 1)
        fj = np.clip(((-z - mr[2]) / h[1]).astype(int), 0, cand["first_hit"].shape[1] - 1)
        t0 = cand["first_hit"][fi, fj].astype(np.float32) * FRAME_DT
        t0[cand["first_hit"][fi, fj] < 0] = -1.0
        self.slot_spawn_t0[p] = -1.0
        self.slot_spawn_t0[p, :m] = torch.from_numpy(t0).to(d)
        self.slot_key[p] = (scene, c)
        self.slot_sid[p] = self.src_index[(scene, c)]
        latest = self.pool.t_end - self.cfg.max_steps * self.cfg.dt - self.cfg.dt
        sl = torch.tensor([p], device=d)
        self.slot_bin_ok[p] = torch.stack([self._spawn_mask(sl, float(self.edges[b]), float(self.edges[b + 1]), latest).any()
                                           for b in range(len(self.edges) - 1)])
        if isinstance(self.curriculum, CellCurriculum):
            self.curriculum.on_reload(self.src_index[(scene, c)])

    # ------------------------------------------------------------------ state
    def _alloc_state(self):
        N, d, c = self.N, self.device, self.cfg
        z = lambda *s, dt=torch.float32: torch.zeros((N,) + s, dtype=dt, device=d)
        self.slot = z(dt=torch.long)
        self.pos, self.yaw, self.h, self.t = z(2), z(), z(), z()
        self.arm = z()  # arm_active: arm angle in the agent frame
        self.t0, self.steps = z(), z(dt=torch.long)
        self.origin, self.yaw0 = z(2), z()
        self.geo0, self.geo_prev, self.path = z(), z(), z()
        self.collisions, self.declares = z(), z()
        self.readings = z(self.S, c.substeps)
        self.hist = z(c.hist_len, self.token_dim)
        self.map = z(3, c.map_size, c.map_size)  # sum, count, max of gas features
        self.map2 = z(2, c.map_size, c.map_size)  # mem_map: sum of squares, last visit (s since the episode start)
        self.ema, self.emad, self.var = z(len(TAUS)), z(len(TAUS)), z(2)  # mem_traces state
        self.r_max, self.t_max, self.t_rise, self.r_prev = z(), z(), z(), z()
        self.fresh = torch.ones(N, dtype=torch.bool, device=d)
        self.best_val, self.best_pos = z(), z(2)
        self.prev_action = z(self.act_dim)
        self.collided = z()
        self.mir, self.gain, self.max_gas = torch.ones(N, device=d), torch.ones(N, device=d), z()
        self.spawn_range = (c.spawn_min, c.spawn_max)

    def nav_lookup(self, slot, xz):
        o = self.slot_origin[slot]
        i = ((xz[..., 0] - o[..., 0]) / 0.05).floor().long()
        j = ((xz[..., 1] - o[..., 1]) / 0.05).floor().long()
        ok = (i >= 0) & (i < self.NX) & (j >= 0) & (j < self.NZ)
        return ok & self.slot_nav[slot, i.clamp(0, self.NX - 1), j.clamp(0, self.NZ - 1)], i.clamp(0, self.NX - 1), j.clamp(0, self.NZ - 1)

    def geodesic(self, slot, xz):
        _, i, j = self.nav_lookup(slot, xz)
        return self.slot_geo[slot, i, j].float()

    def reset(self, env_ids=None, slots=None, spawn_idx=None, yaw=None, t0=None, sense=True, xz=None):
        """Reset envs. Optionally force their slot / spawn index / yaw / start time (evaluation), or the spawn
        position itself (`xz`, e.g. a node of the paper's graph; then spawn_idx is not used and t0 must be given)."""
        ids = torch.arange(self.N, device=self.device) if env_ids is None else env_ids
        if len(ids) == 0:
            return
        B, d, c = len(ids), self.device, self.cfg
        lo, hi = self.spawn_range
        latest = self.pool.t_end - c.max_steps * c.dt - c.dt
        lo = torch.full((B, 1), float(lo), device=d)
        hi = torch.full((B, 1), float(hi), device=d)
        if slots is None:
            slots = torch.randint(0, c.num_slots, (B,), device=d, generator=self.gen)
            for _ in range(20):
                ok = self._spawn_mask(slots, lo, hi, latest).any(1)
                if ok.all():
                    break
                slots = torch.where(ok, slots, torch.randint(0, c.num_slots, (B,), device=d, generator=self.gen))
            if self.curriculum is not None and spawn_idx is None:
                slots, lo, hi = self._curriculum_draw(ids, slots, lo, hi)
        if xz is not None:
            assert t0 is not None, "a forced spawn position needs its start time"
            spawn_idx = torch.zeros(B, dtype=torch.long, device=d)
        if spawn_idx is None:
            mask = self._spawn_mask(slots, lo, hi, latest)
            empty = ~mask.any(1)
            if empty.any():  # relax the distance band rather than fail
                mask[empty] = self._spawn_mask(slots[empty], 0.0, 1e3, latest)
            spawn_idx = torch.multinomial(mask.float() + 1e-12, 1, generator=self.gen)[:, 0]
        if yaw is None:
            yaw = torch.rand(B, device=d, generator=self.gen) * 2 * math.pi
        ij = self.slot_spawn[slots, spawn_idx]
        o = self.slot_origin[slots]
        pos = torch.stack([o[:, 0] + (ij[:, 0] + 0.5) * 0.05, o[:, 1] + (ij[:, 1] + 0.5) * 0.05], 1) if xz is None else xz
        self.slot[ids] = slots
        self.pos[ids], self.yaw[ids] = pos, yaw
        self.origin[ids], self.yaw0[ids] = pos, yaw
        if t0 is not None:
            self.t[ids] = t0
        elif c.start_mode == "random":
            w0, w1 = c.start_window
            self.t[ids] = w0 + torch.rand(B, device=d, generator=self.gen) * (min(w1, latest) - w0)
        else:
            self.t[ids] = self.slot_spawn_t0[slots, spawn_idx].clamp(min=0)
        self.t0[ids] = self.t[ids]
        self.h[ids] = c.h_fixed
        self.arm[ids] = 0.0
        self.steps[ids] = 0
        self.geo0[ids] = self.slot_spawn_geo[slots, spawn_idx] if xz is None else self.geodesic(slots, pos)
        self.geo_prev[ids] = self.geo0[ids]
        self.path[ids] = 0
        self.collisions[ids] = 0
        self.declares[ids] = 0
        self.collided[ids] = 0
        self.hist[ids] = 0
        self.map[ids] = 0
        self.map2[ids, 0] = 0
        self.map2[ids, 1] = -1.0
        self.fresh[ids] = True
        self.best_val[ids] = -1.0
        self.best_pos[ids] = pos
        self.prev_action[ids] = 0
        if c.mirror:
            self.mir[ids] = torch.where(torch.rand(B, device=d, generator=self.gen) < 0.5, -1.0, 1.0)
        g0, g1 = c.gain_range
        self.gain[ids] = g0 + torch.rand(B, device=d, generator=self.gen) * (g1 - g0)
        self.max_gas[ids] = 0
        if not sense:
            return
        # initial sniff: substeps samples over the last dt before t0 at the spawn point
        zero = torch.zeros(B, device=d)
        self._sense(ids, [(pos, self.h[ids], self.t[ids] - (c.substeps - 1 - k) * c.dt / c.substeps)
                          for k in range(c.substeps)], zero, zero)

    def _curriculum_draw(self, ids, slots, lo, hi):
        """Replace the non-uniform share of draws by curriculum cells (slot, distance bin)."""
        B, d, cur = len(ids), self.device, self.curriculum
        nb = len(self.edges) - 1
        sel = torch.rand(B, device=d, generator=self.gen) >= cur.uniform_frac
        k = int(sel.sum())
        if k == 0:
            return slots, lo, hi
        if isinstance(cur, CellCurriculum):
            w = cur.weights(self.slot_sid, self.slot_bin_ok).reshape(-1)
            cell = torch.multinomial(w, k, replacement=True, generator=self.gen)
            new_slot, b = cell // nb, cell % nb
        else:
            b = cur.level[ids[sel]]
            ok = self.slot_bin_ok[:, b].T.float()  # (k, P)
            ok[ok.sum(1) == 0] = 1.0
            new_slot = torch.multinomial(ok, 1, generator=self.gen)[:, 0]
        slots, lo, hi = slots.clone(), lo.clone(), hi.clone()
        slots[sel] = new_slot
        lo[sel, 0] = self.edges[b]
        hi[sel, 0] = self.edges[b + 1]
        return slots, lo, hi

    def _spawn_mask(self, slots, lo, hi, latest):
        g = self.slot_spawn_geo[slots]
        if self.cfg.start_mode == "random":
            return (g >= lo) & (g <= hi)
        t0 = self.slot_spawn_t0[slots]
        return (g >= lo) & (g <= hi) & (t0 >= 0) & (t0 <= latest)

    def _inlet_xz(self, ids, pos, yaw, arm=None):
        """(B, SH, 2) horizontal inlet positions; 'left' is the agent's (mirrored) left. arm_active: the inlet sits at
        arm_radius along the arm angle `arm` (default: the current one)."""
        fwd = torch.stack([torch.cos(yaw), torch.sin(yaw)], 1)
        left = torch.stack([-torch.sin(yaw), torch.cos(yaw)], 1) * self.mir[ids, None]
        if self.is_arm:
            phi = self.arm[ids] if arm is None else arm
            horiz = self.cfg.arm_radius * torch.stack([torch.cos(phi), torch.sin(phi)], 1)[:, None, :]  # (B, 1, 2)
        else:
            horiz = self.horiz[None]
        return pos[:, None, :] + horiz[..., 0:1] * fwd[:, None, :] + horiz[..., 1:2] * left[:, None, :]

    def _sensor_points(self, ids, pos, yaw, h, arm=None):
        """(B, S, 3) habitat points: horizontal inlets x heights (fixed-height layouts) or x the inlet height h."""
        xz = self._inlet_xz(ids, pos, yaw, arm)
        floor = self.slot_origin[self.slot[ids], 2]
        if self.cfg.sensor in FIXED_HEIGHTS:
            hts = self.heights[None, :].expand(len(ids), -1)
        else:
            hts = h[:, None]
        xz = xz[:, :, None, :].expand(-1, -1, self.SV, -1)
        y = (floor[:, None, None] + hts[:, None, :]).expand(-1, self.SH, -1)
        pts = torch.stack([xz[..., 0], y, xz[..., 1]], -1)
        return pts.reshape(len(ids), self.S, 3)

    def _sense(self, ids, samples, v, w):
        """samples: list over substeps of (pos (B,2), h (B,), t (B,)[, arm angle (B,)]). Updates readings/map/hist."""
        c = self.cfg
        slot = self.slot[ids]
        B = len(ids)
        feats = []
        for k, smp in enumerate(samples):
            pos, h, t = smp[:3]
            arm = smp[3] if len(smp) > 3 else None
            pts = self._sensor_points(ids, pos, self.yaw[ids], h, arm)
            ppm, _ = self.pool.query(slot[:, None].expand(-1, self.S).reshape(-1), pts.reshape(-1, 3),
                                     t[:, None].expand(-1, self.S).reshape(-1))
            g = gas_feature(ppm.view(B, self.S) * self.gain[ids, None], c.gas_scale_ppm)
            feats.append(g)
            self.max_gas[ids] = torch.maximum(self.max_gas[ids], g.max(1).values)
            # memory map: one value per horizontal inlet (max over heights)
            gh = g.view(B, self.SH, self.SV).max(2).values
            xz = self._inlet_xz(ids, pos, self.yaw[ids], arm)
            rel = xz - self.origin[ids][:, None, :]
            G = c.map_size
            u = (rel[..., 0] / c.map_res).floor().long() + G // 2
            q = (rel[..., 1] / c.map_res).floor().long() + G // 2
            inb = (u >= 0) & (u < G) & (q >= 0) & (q < G)
            env = ids[:, None].expand(-1, self.SH)[inb]
            cell = (u.clamp(0, G - 1) * G + q.clamp(0, G - 1))[inb]
            vals = gh[inb]
            m = self.map.view(-1)
            m.index_add_(0, (env * 3 + 0) * G * G + cell, vals)
            m.index_add_(0, (env * 3 + 1) * G * G + cell, torch.ones_like(vals))
            m.scatter_reduce_(0, (env * 3 + 2) * G * G + cell, vals, reduce="amax")
            if c.mem_map:
                m2 = self.map2.view(-1)
                m2.index_add_(0, (env * 2 + 0) * G * G + cell, vals * vals)
                el = (t - self.t0[ids])[:, None].expand(-1, self.SH)[inb]
                m2.scatter_reduce_(0, (env * 2 + 1) * G * G + cell, el, reduce="amax")
            best = gh.max(1)
            arg = gh.argmax(1)
            better = best.values > self.best_val[ids]
            self.best_val[ids] = torch.where(better, best.values, self.best_val[ids])
            bp = xz[torch.arange(B, device=self.device), arg]
            self.best_pos[ids] = torch.where(better[:, None], bp, self.best_pos[ids])
        self.readings[ids] = torch.stack(feats, 2)
        if c.mem_traces:
            self._update_traces(ids, self.readings[ids].mean((1, 2)))
        hn = (self.h[ids] - c.h_min) / (c.h_max - c.h_min)
        token = [self.readings[ids].reshape(B, -1), hn[:, None], v[:, None], w[:, None], self.collided[ids][:, None]]
        if self.is_arm:
            token += [torch.cos(self.arm[ids])[:, None], torch.sin(self.arm[ids])[:, None]]
        token = torch.cat(token, 1)
        self.hist[ids] = torch.cat([self.hist[ids][:, 1:], token[:, None]], 1)

    # ------------------------------------------------------------------ step
    def step(self, action):
        c, d = self.cfg, self.device
        a = action.clamp(-1, 1)
        if c.lock_dims:
            a = a.clone()
            a[:, list(c.lock_dims)] = 0.0
        all_ids = torch.arange(self.N, device=d)
        v = (a[:, 0] + 1) / 2 * c.v_max
        w = a[:, 1] * c.w_max  # commanded; the mirrored world turns the other way
        h_target = c.h_min + (a[:, 2] + 1) / 2 * (c.h_max - c.h_min) if c.sensor in ACTIVE else self.h
        declare = a[:, -1] > 0
        h_start = self.h.clone()
        if self.is_arm:  # arm angle target in [-pi, pi], approached along the shorter arc
            arm_start = self.arm.clone()
            arm_delta = torch.remainder(a[:, 3] * math.pi - arm_start + math.pi, 2 * math.pi) - math.pi
        sub = c.dt / c.substeps
        samples = []
        collided = torch.zeros(self.N, dtype=torch.bool, device=d)
        for k in range(1, c.substeps + 1):
            self.yaw = torch.remainder(self.yaw + w * self.mir * sub, 2 * math.pi)
            step = torch.stack([torch.cos(self.yaw), torch.sin(self.yaw)], 1) * (v * sub)[:, None]
            cand = self.pos + step
            ok, _, _ = self.nav_lookup(self.slot, cand)
            self.pos = torch.where(ok[:, None], cand, self.pos)
            self.path += torch.where(ok, v * sub, torch.zeros_like(v))
            collided |= ~ok & (v > 1e-3)
            self.h = h_start + (h_target - h_start) * k / c.substeps
            if self.is_arm:
                self.arm = torch.remainder(arm_start + arm_delta * k / c.substeps + math.pi, 2 * math.pi) - math.pi
                samples.append((self.pos.clone(), self.h.clone(), self.t + k * sub, self.arm.clone()))
            else:
                samples.append((self.pos.clone(), self.h.clone(), self.t + k * sub))
        self.collided = collided.float()
        self.t = self.t + c.dt
        self.steps += 1
        self._sense(all_ids, samples, v / c.v_max, w / c.w_max)
        self.prev_action = a

        geo = self.geodesic(self.slot, self.pos)
        success = declare & (geo <= c.success_radius)
        false_decl = declare & ~success
        elapsed = (self.steps.float() / c.max_steps).clamp(max=1.0)  # past max_steps only with run_to_end
        r = c.r_progress * (self.geo_prev - geo) + c.r_time + c.r_collision * self.collided
        r = r + success.float() * (c.r_success + c.r_success_time * (1 - elapsed)) + c.r_false_declare * false_decl.float()
        self.geo_prev = geo
        self.collisions += self.collided
        self.declares += declare.float()
        timeout = self.t + c.dt > self.pool.t_end if c.run_to_end else self.steps >= c.max_steps
        done = success | timeout | (false_decl & c.declare_ends)
        info = {}
        if done.any():
            idx = done.nonzero()[:, 0]
            s = success[idx].float()
            info = dict(
                success=s, spl=s * self.geo0[idx] / torch.maximum(self.path[idx], self.geo0[idx]),
                final_geo=geo[idx], geo0=self.geo0[idx], length=self.steps[idx].float(),
                collisions=self.collisions[idx], declares=self.declares[idx], slot=self.slot[idx].clone(),
                max_gas=self.max_gas[idx].clone(), time=self.steps[idx].float() * c.dt,
            )
            if isinstance(self.curriculum, CellCurriculum):
                self.curriculum.update(self.slot_sid[self.slot[idx]], self.geo0[idx], success[idx])
            elif isinstance(self.curriculum, LevelCurriculum):
                self.curriculum.update(idx, success[idx], geo[idx], self.geo0[idx])
            self.reset(idx)
        return self._observe(), r, done, info

    # ------------------------------------------------------------------ observation
    def _range_scan(self):
        c = self.cfg
        ang = self.yaw[:, None] + self.mir[:, None] * torch.arange(c.num_rays, device=self.device) * (2 * math.pi / c.num_rays)
        steps = torch.arange(1, int(c.ray_max / 0.05) + 1, device=self.device) * 0.05
        dirs = torch.stack([torch.cos(ang), torch.sin(ang)], -1)
        pts = self.pos[:, None, None, :] + dirs[:, :, None, :] * steps[None, None, :, None]
        ok, _, _ = self.nav_lookup(self.slot[:, None, None].expand(-1, c.num_rays, len(steps)), pts)
        blocked = ~ok
        first = torch.where(blocked.any(-1), blocked.float().argmax(-1), torch.full_like(blocked[..., 0], len(steps), dtype=torch.long))
        return (first.float() * 0.05) / c.ray_max

    def _ego_map(self):
        c = self.cfg
        cnt = self.map[:, 1]
        mean = self.map[:, 0] / cnt.clamp(min=1)
        return self._ego_crop(torch.stack([mean, torch.log1p(cnt) / 3, self.map[:, 2]], 1), c.map_res, c.crop)

    def _update_traces(self, ids, r):
        """One step of the memory traces for envs ids with the step's mean inlet reading r (as memory_bench.py)."""
        f = self.fresh[ids]
        ema, emad, var = self.ema[ids], self.emad[ids], self.var[ids]
        k = self.taus
        ema_n = ema + (r[:, None] - ema) / k
        emad_n = emad + ((r - self.r_prev[ids]).abs()[:, None] - emad) / k
        var_n = var + ((r - ema_n[:, 1])[:, None] ** 2 - var) / self.taus[1:3]
        mx, tm, tr = self.r_max[ids], self.t_max[ids], self.t_rise[ids]
        better = r > mx
        rise = r > ema_n[:, 2] + 0.05
        sel = lambda a, b: torch.where(f.view(-1, *([1] * (a.dim() - 1))), a, b)
        self.ema[ids] = sel(r[:, None].expand_as(ema), ema_n)
        self.emad[ids] = sel(torch.zeros_like(emad), emad_n)
        self.var[ids] = sel(torch.zeros_like(var), var_n)
        self.r_max[ids] = sel(r, torch.where(better, r, mx))
        self.t_max[ids] = sel(torch.zeros_like(tm), torch.where(better, torch.zeros_like(tm), tm + 1))
        self.t_rise[ids] = sel(torch.zeros_like(tr), torch.where(rise, torch.zeros_like(tr), tr + 1))
        self.r_prev[ids] = r
        self.fresh[ids] = False

    def _traces(self):
        r = self.readings[:, :self.SV].mean((1, 2))
        return torch.cat([self.ema, r[:, None] - self.ema, self.emad, self.var.sqrt(), (self.r_max - r)[:, None],
                          torch.log1p(self.t_max)[:, None] / 6, torch.log1p(self.t_rise)[:, None] / 6], 1)

    def _ego_map_plus(self):
        """mem_map channels: per-cell std of the reading, recency (log s since the last visit; 1 if never visited)
        and cell mean minus the slowest memory trace (the current background; 0 for unvisited cells)."""
        c = self.cfg
        cnt = self.map[:, 1]
        mean = self.map[:, 0] / cnt.clamp(min=1)
        std = (self.map2[:, 0] / cnt.clamp(min=1) - mean ** 2).clamp(min=0).sqrt()
        el = (self.t - self.t0)[:, None, None]
        rec = torch.where(self.map2[:, 1] >= 0, torch.log1p((el - self.map2[:, 1]).clamp(min=0)) / 6, torch.ones_like(cnt))
        bg = self.ema[:, -1] if c.mem_traces else self.readings[:, :self.SV].mean((1, 2))
        rel = torch.where(cnt > 0, mean - bg[:, None, None], torch.zeros_like(cnt))
        return self._ego_crop(torch.stack([std, rec, rel], 1), c.map_res, c.crop)

    def _ego_map_coarse(self):
        """The gas map pooled to coarse_res m cells (mean / visit count / max), cropped around the agent."""
        c = self.cfg
        k = int(round(c.coarse_res / c.map_res))
        s = F.avg_pool2d(self.map[:, :2], k) * (k * k)
        mean = s[:, 0] / s[:, 1].clamp(min=1)
        img = torch.stack([mean, torch.log1p(s[:, 1]) / 5, F.max_pool2d(self.map[:, 2:], k)[:, 0]], 1)
        return self._ego_crop(img, c.coarse_res, c.coarse_crop)

    def _ego_crop(self, img, res, K):
        """K x K cells of a world-aligned map img (N, C, G, G; centered on the episode origin, res m per cell)
        around the agent, rows along the heading, columns along the agent's left."""
        G = img.shape[-1]
        off = (torch.arange(K, device=self.device) - K // 2).float() * res
        fa, la = torch.meshgrid(off, off, indexing="ij")
        cy, sy = torch.cos(self.yaw)[:, None, None], torch.sin(self.yaw)[:, None, None]
        la = la * self.mir[:, None, None]
        wx = self.pos[:, 0, None, None] + fa * cy - la * sy
        wz = self.pos[:, 1, None, None] + fa * sy + la * cy
        u = (wx - self.origin[:, 0, None, None]) / res + G // 2  # continuous map coords (cell units)
        q = (wz - self.origin[:, 1, None, None]) / res + G // 2
        grid = torch.stack([(q / G) * 2 - 1, (u / G) * 2 - 1], -1)  # x -> width (q), y -> height (u)
        out = F.grid_sample(img, grid, mode="nearest", padding_mode="zeros", align_corners=False)
        return out.reshape(self.N, -1)

    def _observe(self):
        c = self.cfg
        cy, sy, m = torch.cos(self.yaw), torch.sin(self.yaw), self.mir

        def to_agent(vec):
            return torch.stack([vec[:, 0] * cy + vec[:, 1] * sy, (-vec[:, 0] * sy + vec[:, 1] * cy) * m], 1)

        rel0 = self.pos - self.origin
        c0, s0 = torch.cos(self.yaw0), torch.sin(self.yaw0)
        pose = torch.stack([(rel0[:, 0] * c0 + rel0[:, 1] * s0) / 10, (-rel0[:, 0] * s0 + rel0[:, 1] * c0) * m / 10,
                            torch.cos(self.yaw - self.yaw0), torch.sin(self.yaw - self.yaw0) * m], 1)
        best = torch.cat([to_agent(self.best_pos - self.pos) / 5, self.best_val[:, None].clamp(min=0),
                          (self.readings[:, :self.SV].mean((1, 2)) - self.best_val.clamp(min=0))[:, None]], 1)
        # capped at 1: past max_steps (run_to_end evaluation) the policy keeps seeing its training range
        tfeat = torch.stack([(self.steps.float() / c.max_steps).clamp(max=1.0), self.t / self.pool.t_end], 1)
        hn = ((self.h - c.h_min) / (c.h_max - c.h_min))[:, None]
        parts = [self.hist.reshape(self.N, -1), self._ego_map(), self._range_scan(), pose, best, tfeat, hn,
                 self.prev_action]
        if self.is_arm:
            parts.insert(-1, torch.stack([torch.cos(self.arm), torch.sin(self.arm)], 1))
        if c.coarse_crop:
            parts.append(self._ego_map_coarse())
        if c.mem_traces:
            parts.append(self._traces())
        if c.mem_map:
            parts.append(self._ego_map_plus())
        return torch.cat(parts, 1)

    def gas_patch(self, size=7, spacing=0.75, future=5.0):
        """Privileged teacher features (odorsim/rl/teacher_student.py): the gas feature on an egocentric size x size
        horizontal grid (rows along the heading, columns along the agent's mirrored left, `spacing` m apart) at the
        task's sensing heights (cfg.array_heights), now and `future` s ahead (clamped to the recording; None: now only),
        with the episode's sensor gain. Points in solids or outside the gas domain read 0. Returns
        (N, times * size^2 * heights)."""
        d = self.device
        off = (torch.arange(size, device=d) - size // 2).float() * spacing
        fa, la = torch.meshgrid(off, off, indexing="ij")
        fa, la = fa.reshape(-1), la.reshape(-1)
        cy, sy = torch.cos(self.yaw)[:, None], torch.sin(self.yaw)[:, None]
        la = la[None] * self.mir[:, None]
        x = self.pos[:, 0, None] + fa[None] * cy - la * sy
        z = self.pos[:, 1, None] + fa[None] * sy + la * cy
        hts = torch.tensor(self.cfg.array_heights, device=d)
        floor = self.slot_origin[self.slot, 2]
        P, H = x.shape[1], len(hts)
        pts = torch.stack([x[:, :, None].expand(-1, -1, H), (floor[:, None, None] + hts[None, None]).expand(-1, P, -1),
                           z[:, :, None].expand(-1, -1, H)], -1).reshape(-1, 3)
        slot = self.slot[:, None].expand(-1, P * H).reshape(-1)
        out = []
        for dt in (0.0,) + (() if future is None else (future,)):
            t = (self.t + dt).clamp(max=self.pool.t_end)[:, None].expand(-1, P * H).reshape(-1)
            ppm, _ = self.pool.query(slot, pts, t)
            out.append(gas_feature(ppm.view(self.N, P * H) * self.gain[:, None], self.cfg.gas_scale_ppm))
        return torch.cat(out, 1)

    def geo_direction(self, radius=0.3, k=16):
        """Privileged label for the direction world model (results/README Section 12): the unit direction, in the
        agent frame (forward, mirrored left), to the point on a circle of `radius` m around the agent with the
        smallest geodesic distance to the source, i.e. the first step of the shortest path. Returns (N, 2) and
        whether the agent is already within `radius` of the source (then the direction is the straight line)."""
        ang = torch.arange(k, device=self.device) * (2 * math.pi / k)
        cand = self.pos[:, None, :] + radius * torch.stack([torch.cos(ang), torch.sin(ang)], 1)[None]
        g = self.geodesic(self.slot[:, None].expand(-1, k), cand)
        best = cand[torch.arange(self.N, device=self.device), g.argmin(1)] - self.pos
        here = self.geodesic(self.slot, self.pos)
        straight = self.slot_src[self.slot][:, [0, 2]] - self.pos
        near = here <= radius
        vec = torch.where(near[:, None], straight, best)
        cy, sy = torch.cos(self.yaw), torch.sin(self.yaw)
        loc = torch.stack([vec[:, 0] * cy + vec[:, 1] * sy, (-vec[:, 0] * sy + vec[:, 1] * cy) * self.mir], 1)
        return loc / loc.norm(dim=1, keepdim=True).clamp(min=1e-6), near

    def privileged(self):
        """Critic-only features: source position in the agent frame, geodesic and straight-line distance."""
        cy, sy = torch.cos(self.yaw), torch.sin(self.yaw)
        vec = self.slot_src[self.slot][:, [0, 2]] - self.pos
        loc = torch.stack([vec[:, 0] * cy + vec[:, 1] * sy, (-vec[:, 0] * sy + vec[:, 1] * cy) * self.mir], 1)
        dist = vec.norm(dim=1, keepdim=True)
        geo = self.geodesic(self.slot, self.pos)[:, None]
        return torch.cat([loc / 5, loc / dist.clamp(min=1e-3), dist / 10, geo / 10], 1)
