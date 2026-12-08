"""Stage B envs: the stage A dynamics and gas, with a habitat depth image instead of the navmesh range scan.

DepthEnv: observation = [stage A observation without the 32-ray scan | depth / max_depth, flattened].
The full stage A observation (with the scan) stays available as `teacher_obs()` for a stage A teacher.
GridDepthEnv: the paper method's discrete-action env with its 128x128 depth in raw metres (as the original).

Synchronous use: step() / _observe() render before returning. The trainers use the split form
step(defer=True) ... render_start() ... finish() to overlap rendering with gradient updates.
"""
import torch

from odorsim.odorspaces_method import GridEnv
from odorsim.depth import DepthRenderer
from odorsim.vec_env import VecOdorEnv


class _DepthMixin:
    def _init_depth(self, res, cam_height, max_depth):
        self.depth_res, self.max_depth = res, max_depth
        self.slot_scene = torch.zeros(self.cfg.num_slots, dtype=torch.long, device=self.device)
        for p, k in enumerate(self.slot_key):
            if k is not None:
                self.slot_scene[p] = self.scenes.index(k[0])
        self.renderer = DepthRenderer(self.scenes, {s: self.assets[s].floor_y for s in self.scenes}, self.N, res=res,
                                      cam_height=cam_height, max_depth=max_depth,
                                      gpu=self.device.index or 0)
        self.defer = False

    def _set_slot(self, p, scene, c, cand):
        super()._set_slot(p, scene, c, cand)
        if hasattr(self, "slot_scene"):
            self.slot_scene[p] = self.scenes.index(scene)

    def render_start(self):
        self.renderer.start(self.slot_scene[self.slot].cpu().numpy(), self.pos.cpu().numpy(), self.yaw.cpu().numpy())

    def render_wait(self):
        """(N, res, res) uint8 on the device, mirrored for envs with a reflected world."""
        img = torch.from_numpy(self.renderer.wait()).to(self.device)
        return torch.where((self.mir < 0)[:, None, None], img.flip(-1), img)

    def close(self):
        self.renderer.close()


class DepthEnv(_DepthMixin, VecOdorEnv):
    def __init__(self, cfg, scenes, device, seed=0, loader_workers=4, depth_res=64, cam_height=0.5, max_depth=10.0):
        super().__init__(cfg, scenes, device, seed, loader_workers)
        c = cfg
        self.teacher_dim = self.obs_dim
        self.scan_lo = c.hist_len * self.token_dim + 3 * c.crop * c.crop
        self.scan_hi = self.scan_lo + c.num_rays
        self.vec_dim = self.teacher_dim - c.num_rays
        self._init_depth(depth_res, cam_height, max_depth)
        self.img_shape = (depth_res, depth_res)
        self.obs_dim = self.vec_dim + depth_res * depth_res

    def teacher_obs(self):
        return VecOdorEnv._observe(self)

    def _vec(self):
        full = VecOdorEnv._observe(self)
        return torch.cat([full[:, :self.scan_lo], full[:, self.scan_hi:]], 1)

    def finish(self):
        img = self.render_wait()
        return torch.cat([self._vec(), img.reshape(self.N, -1).float() / 255.0], 1)

    def _observe(self):
        if not hasattr(self, "renderer"):  # base constructor: stage A layout, fixed up in __init__
            return VecOdorEnv._observe(self)
        if self.defer:
            return None
        self.render_start()
        return self.finish()

    def step(self, action, defer=False):
        self.defer = defer
        try:
            return super().step(action)
        finally:
            self.defer = False


class GridDepthEnv(_DepthMixin, GridEnv):
    def __init__(self, cfg, scenes, device, seed=0, loader_workers=4, depth_res=128, cam_height=0.5, max_depth=10.0):
        super().__init__(cfg, scenes, device, seed, loader_workers)
        self._init_depth(depth_res, cam_height, max_depth)
        self.obs_dim = 40 + 20 * self.wait + depth_res * depth_res

    def finish(self):
        img = self.render_wait().reshape(self.N, -1).float() * (self.max_depth / 255.0)  # raw metres, as the original
        return torch.cat([self.gps.reshape(self.N, -1), self.gas_obs, img], 1)

    def _observe(self):
        if not hasattr(self, "renderer"):
            return GridEnv._observe(self)
        if self.defer:
            return None
        self.render_start()
        return self.finish()

    def step(self, action, defer=False):
        self.defer = defer
        try:
            return super().step(action)
        finally:
            self.defer = False
