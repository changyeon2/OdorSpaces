"""The OdorSpaces paper method ("Ours", Replica configs) re-implemented on the batched continuous env.

Kept from the original code (configs/replica/*/odorspaces.yaml, ppo_trainer.py): 4 discrete actions (turn left/right 90 deg,
forward 0.5 m, stop), per non-stop action move 2.5 s, then sense the task's frames at 0.25 s
(propane 10, fire 4; odorsim/tasks.py), raw kg/m^3 gas at centre/front/right/left/back x the task's
4 heights (propane 0/0.5/1.0/1.5 m, fire 0.5/1.0/1.5/2.0 m) x those frames,
world-frame GPS queue of 10, horizon = until the recording ends, the odorspace_shaped
reward, residual-MLP encoders + LayerNorm + GRU(512), recurrent PPO with its
hyperparameters and the fixed 16-stage distance curriculum.
The agent moves on the original 0.5 m navigation graph (odorsim/paper_graph.py): forward goes to
the neighbour node in the heading direction if the graph has that edge, else it is a collision.
Spawns are graph nodes at the exact graph distance of the curriculum stage (clipped to the
source's [1.5 m, max reachable]), with the original threshold start frame.
Changed (continuous map): gas is the interpolated continuous field at the node positions; in stage A
(no rendering) depth -> 32 ranges over the forward 90 deg (raw metres, MLP to 128-d); stage B
(odorsim/depth_env.GridDepthEnv) restores the 128x128 depth and the original VisualCNN (OSNet(depth="cnn"));
success = stop within `success_radius` (0.5 m) geodesic of the source, as for every method.
"""
import math
from dataclasses import replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from odorsim.gas_pool import FRAME_DT
from odorsim.paper_graph import SceneGraph
from odorsim.tasks import TASKS
from odorsim.vec_env import VecOdorEnv, gas_feature

FRAME = 0.25
MOVE = 10  # frames skipped while moving (frames sensed after each move: TASKS[task]["wait"])
FWD = 0.5
NUM_RAYS, RAY_MAX, FOV = 32, 8.0, math.pi / 2


class GridEnv(VecOdorEnv):
    """Discrete-action OdorSpaces dynamics on the same scenes, sources, spawns and start times."""

    def __init__(self, cfg, scenes, device, seed=0, loader_workers=4):
        tk = TASKS[cfg.task]
        cfg = replace(cfg, sensor="array", array_heights=tk["heights"])
        self.wait = tk["wait"]  # frames sensed after each move
        self.graphs = {s: SceneGraph(s, cfg.task) for s in scenes}
        super().__init__(cfg, scenes, device, seed, loader_workers)
        self.num_actions = 4
        P, M, d = cfg.num_slots, max(len(g.pos) for g in self.graphs.values()), self.device
        self.slot_npos = torch.zeros((P, M, 2), device=d)  # node (x, z)
        self.slot_nbr = torch.full((P, M, 4), -1, dtype=torch.long, device=d)  # neighbour per heading
        self.slot_ndist = torch.full((P, M), -1, dtype=torch.long, device=d)  # graph steps to the source
        self.slot_nt0 = torch.full((P, M), -1.0, device=d)  # start time (s), -1 if never reached
        self.slot_maxk = torch.zeros(P, dtype=torch.long, device=d)
        for p, k in enumerate(self.slot_key):
            if k is not None:
                self._set_graph(p, *k)

    def _set_slot(self, p, scene, c, cand):
        super()._set_slot(p, scene, c, cand)
        if hasattr(self, "slot_npos"):
            self._set_graph(p, scene, c)

    def _set_graph(self, p, scene, c):
        g, d = self.graphs[scene], self.device
        gc = g.cand[self.assets[scene].cand_ids[c]]
        M = len(g.pos)
        self.slot_npos[p] = 0
        self.slot_npos[p, :M] = torch.from_numpy(g.pos[:, [0, 2]]).to(d)
        self.slot_nbr[p] = -1
        self.slot_nbr[p, :M] = torch.from_numpy(g.nbr).to(d)
        self.slot_ndist[p] = -1
        self.slot_ndist[p, :M] = torch.from_numpy(gc["dist"]).to(d)
        self.slot_nt0[p] = -1.0
        self.slot_nt0[p, :M] = torch.from_numpy(np.where(gc["hit"] >= 0, gc["hit"] * FRAME_DT, -1.0).astype(np.float32)).to(d)
        self.slot_maxk[p] = gc["max_k"]

    def _alloc_state(self):
        super()._alloc_state()
        N, d = self.N, self.device
        self.gps = torch.zeros((N, 10, 4), device=d)
        self.gas_obs = torch.zeros((N, 5 * 4 * self.wait), device=d)
        self.n_act = torch.zeros(N, dtype=torch.long, device=d)
        self.node = torch.zeros(N, dtype=torch.long, device=d)
        self.stops = torch.zeros(N, device=d)

    # gas window: (B, 5, 4, wait) raw kg/m^3 and validity, at positions pos, frames [ws, ws + wait)
    def _window(self, ids, pos, ws, centre_only=False):
        pts = self._sensor_points(ids, pos, self.yaw[ids], None)  # (B, 20, 3), order: dir-major, height-minor
        if centre_only:
            pts = pts[:, :4]
        B, S = pts.shape[:2]
        W = self.wait
        tt = ws[:, None] + torch.arange(W, device=self.device) * FRAME  # (B, W)
        slot = self.slot[ids][:, None, None].expand(B, S, W).reshape(-1)
        p = pts[:, :, None, :].expand(B, S, W, 3).reshape(-1, 3)
        ppm, ok = self.pool.query(slot, p, tt[:, None, :].expand(B, S, W).reshape(-1))
        return (ppm / self.pool.to_ppm).view(B, S, W), ok.view(B, S, W)

    def _push_gps(self, ids):
        rel = (self.pos[ids] - self.origin[ids]) / FWD
        head = torch.stack([torch.cos(self.yaw[ids]), torch.sin(self.yaw[ids])], 1).round()
        entry = torch.cat([rel.round(), head], 1)
        self.gps[ids] = torch.cat([self.gps[ids][:, 1:], entry[:, None]], 1)

    def _sense_window(self, ids, ws):
        g, _ = self._window(ids, self.pos[ids], ws)
        self.gas_obs[ids] = g.reshape(len(ids), -1)
        feat = gas_feature(g.amax((1, 2)) * self.pool.to_ppm, self.cfg.gas_scale_ppm)
        self.max_gas[ids] = torch.maximum(self.max_gas[ids], feat)

    def reset(self, env_ids=None, slots=None, spawn_idx=None, yaw=None, t0=None, node=None):
        """As VecOdorEnv.reset, then the spawn moves to a graph node: `node` if given (evaluation, with its t0),
        else a uniform node at the exact graph distance of the current stage (midpoint of spawn_range)."""
        ids = torch.arange(self.N, device=self.device) if env_ids is None else env_ids
        if len(ids) == 0:
            return
        super().reset(ids, slots, spawn_idx, yaw, t0, sense=False)
        sl = self.slot[ids]
        if node is None:
            k = torch.full((len(ids),), int(round(sum(self.spawn_range) / 2 / 0.5)), dtype=torch.long, device=self.device)
            k = torch.minimum(k.clamp(min=3), self.slot_maxk[sl])
            dist = self.slot_ndist[sl]
            score = torch.where((dist >= 0) & (self.slot_nt0[sl] >= 0), (dist - k[:, None]).abs().float(),
                                torch.full_like(dist, 10 ** 6, dtype=torch.float32))
            mask = score <= score.min(1, keepdim=True).values  # the exact bucket, or the nearest non-empty one
            node = torch.multinomial(mask.float(), 1, generator=self.gen)[:, 0]
        self.node[ids] = node
        pos = self.slot_npos[sl, node]
        self.pos[ids], self.origin[ids], self.best_pos[ids] = pos, pos, pos
        self.geo0[ids] = self.geodesic(sl, pos)
        self.geo_prev[ids] = self.geo0[ids]
        if t0 is None:
            self.t[ids] = self.slot_nt0[sl, node]
        self.t0[ids] = self.t[ids]
        y = torch.round(self.yaw[ids] / (math.pi / 2)) * (math.pi / 2)  # world-axis headings
        self.yaw[ids], self.yaw0[ids] = y, y
        self.gps[ids] = 0
        self.n_act[ids] = 0
        self.stops[ids] = 0
        self.max_gas[ids] = 0
        self._push_gps(ids)
        self._sense_window(ids, self.t0[ids])
        self.t[ids] = self.t0[ids] + self.wait * FRAME

    def step(self, action):
        d, c = self.device, self.cfg
        a = action.long()
        ids = torch.arange(self.N, device=d)
        stop = a == 3
        ws = self.t + MOVE * FRAME
        timeout = ~stop & (ws + self.wait * FRAME > self.pool.t_end)
        act = ~stop & ~timeout
        turn = torch.where(a == 0, 1.0, torch.where(a == 1, -1.0, 0.0)) * act
        self.yaw = torch.remainder(self.yaw + turn * math.pi / 2, 2 * math.pi)
        fwd = act & (a == 2)
        heading = torch.round(self.yaw / (math.pi / 2)).long() % 4
        nb = self.slot_nbr[self.slot, self.node, heading]
        moved = fwd & (nb >= 0)  # collision = no graph edge, as in the original
        old_pos = self.pos.clone()
        self.node = torch.where(moved, nb, self.node)
        self.pos = torch.where(moved[:, None], self.slot_npos[self.slot, self.node], self.pos)
        self.path += FWD * moved.float()
        self.collisions += (fwd & ~moved).float()
        self.n_act += act.long()
        self.stops += stop.float()
        self.t = torch.where(act, ws + self.wait * FRAME, self.t)

        # observation of the new pose (only for envs that acted; others keep theirs)
        if act.any():
            aid = act.nonzero()[:, 0]
            self._sense_window(aid, ws[aid])
            self._push_gps(aid)
        # gas progress bonus: centre column at the new vs the old node, same window
        prog = torch.zeros(self.N, device=d)
        if moved.any():
            mid = moved.nonzero()[:, 0]
            new, okn = self._window(mid, self.pos[mid], ws[mid], centre_only=True)
            old, oko = self._window(mid, old_pos[mid], ws[mid], centre_only=True)
            both = (okn & oko).float()
            prog[mid] = ((new - old) * both).sum((1, 2)) / both.sum((1, 2)).clamp(min=1)
            prog[mid] = torch.where(both.sum((1, 2)) > 0, prog[mid], torch.zeros_like(prog[mid]))

        geo = self.geodesic(self.slot, self.pos)
        delta = self.geo_prev - geo
        r = torch.where(delta > 1e-3, 0.5 + 0.4 * (moved & (prog > 1e-6)).float(),
                        torch.where(delta < -1e-3, torch.full_like(delta, -0.25), torch.zeros_like(delta))) * act
        self.geo_prev = torch.where(act, geo, self.geo_prev)
        success = stop & (geo <= c.success_radius)
        elapsed = self.t - self.t0
        avail = (self.pool.t_end - self.t0).clamp(min=1.0)
        r = r + success.float() * (15.0 + 5.0 * (1 - elapsed / avail).clamp(min=0)) - 2.0 * (stop & ~success).float()
        done = stop | timeout
        info = {}
        if done.any():
            idx = done.nonzero()[:, 0]
            s = success[idx].float()
            info = dict(success=s, spl=s * self.geo0[idx] / torch.maximum(self.path[idx], self.geo0[idx]),
                        final_geo=geo[idx], geo0=self.geo0[idx], length=self.n_act[idx].float(),
                        collisions=self.collisions[idx], declares=self.stops[idx], slot=self.slot[idx].clone(),
                        max_gas=self.max_gas[idx].clone(), time=elapsed[idx])
            self.reset(idx)
        return self._observe(), r, done, info

    def _rays(self):
        ang = self.yaw[:, None] + torch.linspace(FOV / 2, -FOV / 2, NUM_RAYS, device=self.device)[None]
        steps = torch.arange(1, int(RAY_MAX / 0.05) + 1, device=self.device) * 0.05
        dirs = torch.stack([torch.cos(ang), torch.sin(ang)], -1)
        pts = self.pos[:, None, None, :] + dirs[:, :, None, :] * steps[None, None, :, None]
        ok, _, _ = self.nav_lookup(self.slot[:, None, None].expand(-1, NUM_RAYS, len(steps)), pts)
        blocked = ~ok
        first = torch.where(blocked.any(-1), blocked.float().argmax(-1), torch.full_like(blocked[..., 0], len(steps), dtype=torch.long))
        return first.float() * 0.05

    def _observe(self):
        if not hasattr(self, "gps"):  # called by the base constructor before _alloc_state finished
            return torch.zeros((self.N, 40 + 20 * self.wait + NUM_RAYS), device=self.device)
        return torch.cat([self.gps.reshape(self.N, -1), self.gas_obs, self._rays()], 1)

    def privileged(self):
        return torch.zeros((self.N, 0), device=self.device)


class MLPEncoder(nn.Module):
    """Residual MLP: x + fc3(gelu(fc2(gelu(fc1(ln(x)))))), hidden 1.5 x dim."""

    def __init__(self, dim):
        super().__init__()
        h = int(1.5 * dim)
        self.ln, self.fc1, self.fc2, self.fc3 = nn.LayerNorm(dim), nn.Linear(dim, h), nn.Linear(h, h), nn.Linear(h, dim)

    def forward(self, x):
        return x + self.fc3(F.gelu(self.fc2(F.gelu(self.fc1(self.ln(x))))))


class VisualCNN(nn.Module):
    """128x128 raw-metre depth -> 128 (models/visual_cnn.py: no ReLU after the third conv, kaiming_normal_(w, a=sqrt(2)))."""

    def __init__(self, res=128):
        super().__init__()
        self.res = res
        self.cnn = nn.Sequential(nn.Conv2d(1, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(), nn.Conv2d(64, 64, 3, 2),
                                 nn.Flatten(), nn.Linear(64 * 6 * 6, 128), nn.ReLU())
        for m in self.cnn:
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nn.init.calculate_gain("relu"))
                nn.init.zeros_(m.bias)

    def forward(self, x):
        lead = x.shape[:-1]
        return self.cnn(x.reshape(-1, 1, self.res, self.res)).reshape(*lead, 128)


class OSNet(nn.Module):
    def __init__(self, hidden=512, depth="rays", gas_dim=200):
        """gas_dim = 5 x 4 x frames sensed per action (propane 200, fire 80)."""
        super().__init__()
        self.gas_dim = gas_dim
        self.gps, self.gas = MLPEncoder(40), MLPEncoder(gas_dim)
        self.depth = VisualCNN() if depth == "cnn" else nn.Sequential(nn.Linear(NUM_RAYS, 128), nn.ReLU())
        self.norm = nn.LayerNorm(168 + gas_dim)
        self.gru = nn.GRU(168 + gas_dim, hidden)
        for n, p in self.gru.named_parameters():
            if "weight" in n:
                nn.init.orthogonal_(p)
            else:
                nn.init.zeros_(p)
        self.actor = nn.Linear(hidden, 4)
        self.critic = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.critic.weight)
        nn.init.zeros_(self.critic.bias)
        self.hidden = hidden

    def features(self, obs):
        g = 40 + self.gas_dim
        return self.norm(torch.cat([self.gps(obs[..., :40]), self.gas(obs[..., 40:g]), self.depth(obs[..., g:])], -1))

    def forward(self, obs, h, masks):
        """obs (T, B, D), h (B, H), masks (T, B): 0 where a new episode starts. Returns logits, values, h."""
        x = self.features(obs)
        T = x.shape[0]
        # one cuDNN call per stretch without episode starts (as habitat's RNNStateEncoder)
        cuts = [0] + ((masks[1:] == 0).any(1).nonzero()[:, 0] + 1).tolist() + [T] if T > 1 else [0, 1]
        outs = []
        for s0, s1 in zip(cuts[:-1], cuts[1:]):
            o, hn = self.gru(x[s0:s1], (h * masks[s0, :, None])[None].contiguous())
            h = hn[0]
            outs.append(o)
        out = torch.cat(outs)
        return self.actor(out), self.critic(out)[..., 0], h


class OSPolicy:
    """Stateful evaluation wrapper (actions are sampled, as in the original evaluation)."""

    def __init__(self, net, n, device, sample=True):
        self.net, self.sample = net, sample
        self.h = torch.zeros((n, net.hidden), device=device)
        self.mask = torch.zeros(n, device=device)

    @torch.no_grad()
    def __call__(self, obs):
        logits, _, self.h = self.net(obs[None], self.h, self.mask[None])
        self.mask = torch.ones_like(self.mask)
        dist = torch.distributions.Categorical(logits=logits[0])
        return dist.sample() if self.sample else logits[0].argmax(-1)


class OSPPO:
    """Recurrent PPO as in the original trainer (clip 0.1 decayed linearly, cosine LR to 0, value clip,
    0.5 x 0.5 value loss, entropy 0.2, 4 epochs, GAE 0.99 / 0.95, timeouts terminal)."""

    def __init__(self, obs_dim, num_envs, total_updates, device, num_steps=150, num_mini_batch=12, seed=0, depth="rays",
                 gas_dim=200):
        torch.manual_seed(seed)
        self.net = OSNet(depth=depth, gas_dim=gas_dim).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=2.5e-4, eps=1e-5)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=total_updates, eta_min=0.0)
        self.U, self.T, self.N, self.M, self.device = total_updates, num_steps, num_envs, num_mini_batch, device
        z = lambda *s: torch.zeros(s, device=device)
        self.obs, self.masks = z(num_steps + 1, num_envs, obs_dim), z(num_steps + 1, num_envs)
        self.h0 = z(num_envs, self.net.hidden)
        self.h = z(num_envs, self.net.hidden)
        self.actions = torch.zeros((num_steps, num_envs), dtype=torch.long, device=device)
        self.logp, self.values, self.rew = z(num_steps, num_envs), z(num_steps + 1, num_envs), z(num_steps, num_envs)
        self.k = 0
        self.updates = 0

    def start(self, obs):
        self.obs[0] = obs
        self.masks[0] = 0

    @torch.no_grad()
    def act(self):
        k = self.k
        logits, v, self.h = self.net(self.obs[k:k + 1], self.h, self.masks[k:k + 1])
        dist = torch.distributions.Categorical(logits=logits[0])
        a = dist.sample()
        self.actions[k], self.logp[k], self.values[k] = a, dist.log_prob(a), v[0]
        return a

    def record(self, obs, rew, done):
        k = self.k
        self.rew[k] = rew
        self.obs[k + 1] = obs
        self.masks[k + 1] = 1 - done.float()
        self.k += 1
        return self.k == self.T

    def update(self):
        u = self.updates + 1
        clip = 0.1 * (1 - (u - 1) / self.U)
        with torch.no_grad():
            _, v, _ = self.net(self.obs[-1:], self.h, self.masks[-1:])
            self.values[-1] = v[0]
            adv = torch.zeros_like(self.rew)
            gae = torch.zeros(self.N, device=self.device)
            for t in reversed(range(self.T)):
                nonterm = self.masks[t + 1]
                delta = self.rew[t] + 0.99 * self.values[t + 1] * nonterm - self.values[t]
                gae = delta + 0.99 * 0.95 * nonterm * gae
                adv[t] = gae
            ret = adv + self.values[:-1]
            adv = (adv - adv.mean()) / (adv.std() + 1e-5)
        info = dict(value_loss=0.0, policy_loss=0.0, entropy=0.0)
        per = self.N // self.M
        for _ in range(4):
            perm = torch.randperm(self.N, device=self.device)
            for i in range(self.M):
                e = perm[i * per:(i + 1) * per]
                logits, v, _ = self.net(self.obs[:-1, e], self.h0[e], self.masks[:-1, e])
                dist = torch.distributions.Categorical(logits=logits)
                lp = dist.log_prob(self.actions[:, e])
                ratio = torch.exp(lp - self.logp[:, e])
                A = adv[:, e]
                pl = -torch.min(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A).mean()
                vo = self.values[:-1, e]
                vc = vo + (v - vo).clamp(-clip, clip)
                vl = 0.5 * torch.max((v - ret[:, e]) ** 2, (vc - ret[:, e]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = 0.5 * vl + pl - 0.2 * ent
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
                info["value_loss"] += vl.item() / (4 * self.M)
                info["policy_loss"] += pl.item() / (4 * self.M)
                info["entropy"] += ent.item() / (4 * self.M)
        self.sched.step()
        self.updates = u
        # carry the last observation / hidden state / mask over to the next rollout
        self.obs[0], self.masks[0] = self.obs[-1].clone(), self.masks[-1].clone()
        self.h0 = self.h.clone()
        self.k = 0
        info.update(lr=self.sched.get_last_lr()[0], clip=clip)
        return info

    def state_dict(self):
        return dict(net=self.net.state_dict(), opt=self.opt.state_dict(), sched=self.sched.state_dict(),
                    updates=self.updates)

    def load_state_dict(self, sd):
        self.net.load_state_dict(sd["net"])
        self.opt.load_state_dict(sd["opt"])
        self.sched.load_state_dict(sd["sched"])
        self.updates = sd["updates"]
