"""Continuous gas fields: query concentration at any position and time.

`GasField` is the contract shared by every gas source (interpolated FDS,
denser FDS, a learned world model). Coordinates are habitat world
coordinates (x, y-up, z) in metres, time is seconds since the start of the
recording, and concentrations are ppm by volume.
"""
from abc import ABC, abstractmethod

import numpy as np

# 10^6 R T / (M p) at the FDS defaults T = 293.15 K, p = 101325 Pa; turns a
# species density in kg/m^3 into ppm (see env.py convert_const).
DENSITY_TO_PPM = {"CO2": 546589.0, "PROPANE": 545522.0}


class GasField(ABC):
    """A gas concentration field c(x, t)."""

    @property
    @abstractmethod
    def time_range(self):
        """(t_start, t_end) in seconds over which `query` is defined."""

    @property
    @abstractmethod
    def bounds(self):
        """((x0, y0, z0), (x1, y1, z1)) of the queryable region, habitat coordinates."""

    @abstractmethod
    def query(self, points, t):
        """Concentration at `points` (N, 3) and times `t` (scalar or (N,)).

        Returns (ppm, valid): float32 (N,) and bool (N,). `valid` is False
        inside solids and outside the domain; ppm is 0 there.
        """

    def query_series(self, points, times):
        """Query the same points at several times; returns (N, T) arrays."""
        points = np.asarray(points, dtype=np.float64)
        out = [self.query(points, t) for t in np.asarray(times, dtype=np.float64)]
        return np.stack([o[0] for o in out], axis=1), np.stack([o[1] for o in out], axis=1)


class GridGasField(GasField):
    """Gas field from a cell-centred FDS grid, interpolated in space and time.

    Space: masked trilinear interpolation over the 8 surrounding cell centres,
    c(x) = sum(w_j m_j c_j) / sum(w_j m_j), with m_j = 1 for fluid cells. This
    matches the FDS INTERPOLATION device; a point whose 8 neighbours are all
    solid is invalid. Outside the outermost cell centres the value is clamped
    (zero-gradient). Time: linear between frames.

    Args:
        data: array-like indexed [i, j, k, frame] in FDS axes (zarr, memmap or
            ndarray); values are species density in kg/m^3.
        mesh_range: (x_min, x_max, y_min, y_max, z_min, z_max) in FDS axes.
        solid: bool (nx, ny, nz), True for solid cells. A point inside a solid
            cell is invalid, as in env.py.
        frame_dt: seconds between frames.
        gas_type: key of DENSITY_TO_PPM.
        passable_cells: solid cells that are treated as fluid, e.g. the propane
            source cell. Their value is the per-frame max over the fluid cells
            among the 8 horizontal neighbours, as env.py substitutes it.
    """

    def __init__(self, data, mesh_range, solid, frame_dt, gas_type, passable_cells=()):
        self.data = data
        self.shape = tuple(int(n) for n in data.shape[:3])
        self.num_frames = int(data.shape[3])
        self.lo = np.array(mesh_range[0::2], dtype=np.float64)
        hi = np.array(mesh_range[1::2], dtype=np.float64)
        self.h = (hi - self.lo) / np.array(self.shape, dtype=np.float64)
        self.hi = hi
        self.solid = np.asarray(solid, dtype=bool)
        if self.solid.shape != self.shape:
            raise ValueError(f"solid mask {self.solid.shape} != grid {self.shape}")
        self.blocked = self.solid.copy()
        self.fill = {}  # passable cell -> (num_frames,) substituted series
        for cell in passable_cells:
            i, j, k = (int(c) for c in cell)
            self.blocked[i, j, k] = False
            i0, j0 = max(i - 1, 0), max(j - 1, 0)
            nb = np.asarray(data[i0:i + 2, j0:j + 2, k, :], dtype=np.float64)
            fluid = ~self.solid[i0:i + 2, j0:j + 2, k].copy()
            fluid[i - i0, j - j0] = False
            if not fluid.any():
                raise ValueError(f"passable cell {cell} has no fluid horizontal neighbour")
            self.fill[(i, j, k)] = nb[fluid].max(axis=0)
        self.frame_dt = float(frame_dt)
        self.to_ppm = DENSITY_TO_PPM[gas_type]

    @property
    def time_range(self):
        return 0.0, (self.num_frames - 1) * self.frame_dt

    @property
    def bounds(self):
        # FDS (x, y, z) -> habitat (x, z_up -> y, -y -> z)
        lo, hi = self.lo, self.hi
        return (lo[0], lo[2], -hi[1]), (hi[0], hi[2], -lo[1])

    @staticmethod
    def habitat_to_fds(points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        return np.stack([points[:, 0], -points[:, 2], points[:, 1]], axis=1)

    @staticmethod
    def cell_of(points, mesh_range, shape):
        """Index of the cell containing each habitat point (env.py get_fds_indices_batch)."""
        lo = np.array(mesh_range[0::2], dtype=np.float64)
        h = (np.array(mesh_range[1::2], dtype=np.float64) - lo) / np.array(shape)
        fds = GridGasField.habitat_to_fds(points)
        return np.clip(np.floor((fds - lo) / h).astype(np.int64), 0, np.array(shape) - 1)

    def _stencil(self, fds_points):
        """Lower-corner cell index (N, 3) and fractional weights (N, 3)."""
        s = (fds_points - self.lo) / self.h - 0.5  # cell-centre coordinates
        n = np.array(self.shape)
        s = np.clip(s, 0.0, n - 1.0)  # zero-gradient outside the outer centres
        i0 = np.minimum(np.floor(s).astype(np.int64), np.maximum(n - 2, 0))
        frac = s - i0
        return i0, frac

    def query(self, points, t):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        N = len(points)
        t = np.broadcast_to(np.asarray(t, dtype=np.float64), (N,))
        fds = self.habitat_to_fds(points)

        inside = np.all((fds >= self.lo - 1e-9) & (fds <= self.hi + 1e-9), axis=1)
        inside &= (t >= self.time_range[0] - 1e-9) & (t <= self.time_range[1] + 1e-9)
        if inside.any():
            cell = np.clip(np.floor((fds[inside] - self.lo) / self.h).astype(np.int64), 0, np.array(self.shape) - 1)
            inside[np.where(inside)[0]] = ~self.blocked[cell[:, 0], cell[:, 1], cell[:, 2]]
        ppm = np.zeros(N, dtype=np.float32)
        valid = np.zeros(N, dtype=bool)
        if not inside.any():
            return ppm, valid

        idx = np.where(inside)[0]
        i0, frac = self._stencil(fds[idx])
        f = np.clip(t[idx] / self.frame_dt, 0.0, self.num_frames - 1.0)
        f0 = np.minimum(np.floor(f).astype(np.int64), max(self.num_frames - 2, 0))
        alpha = f - f0

        # One block read covering every stencil; zarr/memmap friendly.
        lo_c = i0.min(axis=0)
        hi_c = np.minimum(i0.max(axis=0) + 2, self.shape)
        fa, fb = int(f0.min()), int(min(f0.max() + 2, self.num_frames))
        block = np.asarray(
            self.data[lo_c[0]:hi_c[0], lo_c[1]:hi_c[1], lo_c[2]:hi_c[2], fa:fb],
            dtype=np.float64,
        )
        solid = self.blocked[lo_c[0]:hi_c[0], lo_c[1]:hi_c[1], lo_c[2]:hi_c[2]]
        for (i, j, k), series in self.fill.items():
            if all(lo_c[a] <= c < hi_c[a] for a, c in enumerate((i, j, k))):
                block[i - lo_c[0], j - lo_c[1], k - lo_c[2]] = series[fa:fb]

        num = np.zeros(len(idx))
        den = np.zeros(len(idx))
        rel = i0 - lo_c
        ft = f0 - fa
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    ci = np.minimum(rel[:, 0] + dx, block.shape[0] - 1)
                    cj = np.minimum(rel[:, 1] + dy, block.shape[1] - 1)
                    ck = np.minimum(rel[:, 2] + dz, block.shape[2] - 1)
                    w = (
                        (frac[:, 0] if dx else 1.0 - frac[:, 0])
                        * (frac[:, 1] if dy else 1.0 - frac[:, 1])
                        * (frac[:, 2] if dz else 1.0 - frac[:, 2])
                    )
                    w = w * ~solid[ci, cj, ck]
                    t1 = np.minimum(ft + 1, block.shape[3] - 1)
                    c = (1.0 - alpha) * block[ci, cj, ck, ft] + alpha * block[ci, cj, ck, t1]
                    num += w * c
                    den += w

        ok = den > 1e-12
        ppm[idx[ok]] = np.clip(num[ok] / den[ok] * self.to_ppm, 0.0, None)
        valid[idx[ok]] = True
        return ppm, valid
