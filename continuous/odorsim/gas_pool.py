"""GPU pool of FDS gas fields for batched queries (same semantics as field.GridGasField).

Each slot holds one (scene, source) recording, cropped to the lowest `nz` cell
layers, padded to a common (X, Y) size and stored as float16 density. Queries
use masked trilinear interpolation in space and linear interpolation in time.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from odorsim import paths
from odorsim.field import DENSITY_TO_PPM, GridGasField
from odorsim.tasks import DEFAULT, TASKS

FRAME_DT = 0.25


def _read_recording(export, scene, cand_id, nz, tries=6):
    """(X, Y, nz, T) float32 density and the full grid shape of one recording, from <scene>.zarr.zip (the released
    layout) or, if there is no zip, a <scene>.rechunked.zarr directory with the same groups. Retries on read errors
    (shared file systems)."""
    import time

    import zarr

    path, zpath = f"{export}/{scene}.rechunked.zarr", f"{export}/{scene}.zarr.zip"
    for k in range(tries):
        zs = None
        try:
            zs = zarr.ZipStore(zpath, mode="r") if os.path.exists(zpath) else None
            store = zarr.open(path if zs is None else zs, mode="r")
            return np.asarray(store[cand_id][:, :, :nz, :], dtype=np.float32), store[cand_id].shape[:3]
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(30)
        finally:
            if zs is not None:
                zs.close()


def load_candidate(scene, cand_id, src_pos, nz, threshold, hit_layers, time_stride=1, task=DEFAULT):
    """Read one recording of `task` (odorsim/tasks.py) from zarr and prepare it on the CPU.

    Returns data (X, Y, nz, T) float16, with the source cell filled for propane (every
    `time_stride`-th frame), the blocked mask (X, Y, nz), mesh_range, and first_hit
    (X, Y) int32: the first 0.25 s frame at which any cell of layers hit_layers = (lo, hi)
    reaches `threshold` kg/m^3 (-1 if never), computed at full time resolution.
    """
    tk = TASKS[task]
    data, full_shape = _read_recording(tk["export"], scene, cand_id, nz)
    mesh_range = np.load(f"{tk['export']}/{scene}_fds_mesh_range.npy").astype(np.float64)
    solid = np.load(paths.obst_mask(scene))[:, :, :nz].copy()  # one mask for both tasks, as env.py
    i, j, k = GridGasField.cell_of(src_pos, mesh_range, full_shape)[0]
    if tk["fill_source"] and k < nz:
        # env.py semantics: the source cell takes the max of its fluid horizontal neighbours
        i0, j0 = max(i - 1, 0), max(j - 1, 0)
        nb = data[i0:i + 2, j0:j + 2, k, :]
        fluid = ~solid[i0:i + 2, j0:j + 2, k].copy()
        fluid[i - i0, j - j0] = False
        if fluid.any():
            data[i, j, k, :] = nb[fluid].max(axis=0)
            solid[i, j, k] = False
    col = (data[:, :, hit_layers[0]:hit_layers[1], :] >= threshold).any(axis=2)
    first_hit = np.where(col.any(-1), col.argmax(-1), -1).astype(np.int32)
    h = (mesh_range[1::2] - mesh_range[0::2]) / np.array(full_shape)
    return dict(data=data[..., ::time_stride].astype(np.float16), blocked=solid, mesh_range=mesh_range, h=h, first_hit=first_hit)


class GasPool:
    def __init__(self, num_slots, max_xy, nz, num_frames, device, gas_type="PROPANE", time_stride=1):
        num_frames = (num_frames - 1) // time_stride + 1
        self.P, self.nz, self.T = num_slots, nz, num_frames
        self.frame_dt = FRAME_DT * time_stride
        self.X, self.Y = max_xy
        self.device = device
        self.data = torch.zeros((self.P, self.X, self.Y, nz, num_frames), dtype=torch.float16, device=device)
        self.blocked = torch.ones((self.P, self.X, self.Y, nz), dtype=torch.bool, device=device)
        self.shape = torch.ones((self.P, 3), dtype=torch.long, device=device)
        self.lo = torch.zeros((self.P, 3), device=device)
        self.h = torch.full((self.P, 3), 0.2, device=device)
        self.to_ppm = DENSITY_TO_PPM[gas_type]
        self.t_end = (num_frames - 1) * self.frame_dt

    def set_slot(self, p, cand):
        x, y = cand["data"].shape[:2]
        self.data[p].zero_()
        self.data[p, :x, :y] = torch.from_numpy(cand["data"]).to(self.device)
        self.blocked[p] = True
        self.blocked[p, :x, :y] = torch.from_numpy(cand["blocked"]).to(self.device)
        self.lo[p] = torch.tensor(cand["mesh_range"][0::2], dtype=torch.float32)
        self.h[p] = torch.tensor(cand["h"], dtype=torch.float32)
        self.shape[p] = torch.tensor([x, y, self.nz])

    def query(self, slot, points, t):
        """slot (M,) long, points (M, 3) habitat xyz, t (M,) seconds -> ppm (M,), valid (M,)."""
        lo, h, n = self.lo[slot], self.h[slot], self.shape[slot]
        fds = torch.stack([points[:, 0], -points[:, 2], points[:, 1]], 1)
        rel = (fds - lo) / h
        inside = (rel >= -1e-6).all(1) & (rel <= n - 1e-6).all(1) & (t >= 0) & (t <= self.t_end)
        cell = torch.minimum(rel.floor().long().clamp(min=0), n - 1)
        inside &= ~self.blocked[slot, cell[:, 0], cell[:, 1], cell[:, 2]]
        s = torch.minimum((rel - 0.5).clamp(min=0.0), (n - 1).float())
        i0 = torch.minimum(s.floor().long(), (n - 2).clamp(min=0))
        frac = s - i0
        f = (t / self.frame_dt).clamp(0, self.T - 1)
        f0 = torch.minimum(f.floor().long(), torch.tensor(self.T - 2, device=self.device))
        alpha = (f - f0).unsqueeze(1)
        flat = self.data.view(-1)
        num = torch.zeros(len(slot), device=self.device)
        den = torch.zeros(len(slot), device=self.device)
        for dx in (0, 1):
            wx = frac[:, 0] if dx else 1 - frac[:, 0]
            for dy in (0, 1):
                wy = frac[:, 1] if dy else 1 - frac[:, 1]
                for dz in (0, 1):
                    wz = frac[:, 2] if dz else 1 - frac[:, 2]
                    ci, cj, ck = i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz
                    w = wx * wy * wz * (~self.blocked[slot, ci, cj, ck]).float()
                    base = (((slot * self.X + ci) * self.Y + cj) * self.nz + ck) * self.T + f0
                    c = flat[base].float() * (1 - alpha[:, 0]) + flat[base + 1].float() * alpha[:, 0]
                    num += w * c
                    den += w
        ok = inside & (den > 1e-12)
        ppm = torch.where(ok, (num / den.clamp(min=1e-12) * self.to_ppm).clamp(min=0), torch.zeros_like(num))
        return ppm, ok


class CandidateLoader:
    """Loads recordings in background threads (zarr decompression releases the GIL)."""

    def __init__(self, nz, threshold, hit_layers, workers=4, time_stride=1, task=DEFAULT):
        self.nz, self.threshold, self.hit_layers, self.time_stride, self.task = nz, threshold, hit_layers, time_stride, task
        self.pool = ThreadPoolExecutor(workers)

    def submit(self, scene, cand_id, src_pos):
        return self.pool.submit(load_candidate, scene, cand_id, src_pos, self.nz, self.threshold, self.hit_layers,
                                self.time_stride, self.task)
