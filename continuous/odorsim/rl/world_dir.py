"""Direction world model + EXPO-style editing on top of DepthFlashSAC (results/README Section 12).

The world model W reads the actor's input x = [vector obs, depth features] (gas + depth only) and outputs a von Mises
distribution over the most likely direction to the source in the agent's frame (the first step of the shortest
path, env.geo_direction) and a near-source logit. It is trained online by supervised learning on the replay buffer,
with the privileged labels stored at the end of priv (training only). Two ways to use it:

  mode "obs":  the actor and critic also read W's output (mean direction cos / sin, concentration, near
               probability); otherwise plain FlashSAC.
  mode "expo": EXPO (Dong et al., ICLR 2026). A base action comes from a direction sampled from W through a fixed
               pursuit rule (turn towards it, speed by cos, mid height, declare when W says near). The actor is a
               Gaussian edit policy that reads [x, W's output, base action] and adds an edit of at most +-beta.
               In training, actions and TD targets use the on-the-fly policy: N directions from W, their base and
               edited actions, the one with the highest critic value. The critic sees privileged state, so at
               evaluation (gas + depth only) the action is the base action of W's mean direction plus the mean edit.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from odorsim.rl.flashsac import FlashSAC, normalize_all, tanh_log_det
from odorsim.rl.flashsac_depth import DepthFlashSAC, random_shift

WF = 4  # world-model features: cos mu, sin mu, tanh(kappa / 5), near probability
LABELS = 3  # privileged labels at the end of priv: geo direction (forward, left), near


def vm_nll(mu, kappa, ang):
    return -kappa * torch.cos(ang - mu) + torch.log(2 * math.pi * torch.special.i0e(kappa)) + kappa


class DirModel(nn.Module):
    def __init__(self, d_in, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                 nn.ReLU(), nn.Linear(hidden, 3))

    def forward(self, x):
        out = self.net(x)
        return torch.atan2(out[:, 1], out[:, 0]), out[:, :2].norm(dim=1).clamp(max=50.0), out[:, 2]


def pursuit(ang, near_logit, w_turn, active_height):
    a = [2 * torch.cos(ang).clamp(min=0) - 1, (ang / w_turn).clamp(-1, 1)]
    for _ in range(int(active_height)):  # extra actuator dims (height; arm_active also the arm angle): neutral
        a.append(torch.zeros_like(ang))
    a.append(2 * torch.sigmoid(near_logit) - 1)
    return torch.stack(a, -1)


class StudentQ(nn.Module):
    """Unprivileged critic Q_s([x, W features], a), regressed to the privileged critic's min-ensemble value: the best
    estimate of the same value from the student's observations (E[Q_priv | student obs]). Used only to choose among
    candidate actions, at test time as well."""

    def __init__(self, d_in, hidden=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                 nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, xw, a):
        return self.net(torch.cat([xw, a], -1))[..., 0]


GRID = 8  # deterministic candidate directions: W's mean + k * 2 pi / GRID


def grid_candidates(edit_fn, base_fn, xw, mu, near_logit):
    """(B, 2 GRID, A) deterministic candidates: base and mean-edited actions for GRID directions around W's mean."""
    B = len(mu)
    ang = mu[:, None] + torch.arange(GRID, device=mu.device) * (2 * math.pi / GRID)
    ang = torch.remainder(ang + math.pi, 2 * math.pi) - math.pi
    base = base_fn(ang.reshape(-1), near_logit[:, None].expand(-1, GRID).reshape(-1))
    xr = xw[:, None].expand(-1, GRID, -1).reshape(B * GRID, -1)
    edited = edit_fn(xr, base)
    return torch.cat([base.view(B, GRID, -1), edited.view(B, GRID, -1)], 1)


def wfeat(mu, kappa, near_logit):
    return torch.stack([torch.cos(mu), torch.sin(mu), torch.tanh(kappa / 5), torch.sigmoid(near_logit)], 1)


class WorldDirFlashSAC(DepthFlashSAC):
    def __init__(self, vec_dim, img_shape, priv_dim, act_dim, num_envs, total_updates, device, cfg, seed=0,
                 mode="obs", n_samples=8, beta=0.5, w_turn=1.0, active_height=True, act_mode="otf", sel="none"):
        self.mode, self.n_samples, self.beta, self.w_turn, self.active_height = mode, n_samples, beta, w_turn, active_height
        self.vec_dim, self.img_shape, self.feat_dim = vec_dim, tuple(img_shape), 64
        self.teacher, self.bc_coef, self.bc_frac, self.total_updates = False, 0.0, 0.0, total_updates
        self.aux_dims, self.aux_coef, self.scene_classes, self.adv_coef = (), 0.0, 0, 0.0
        extra = WF + (act_dim if mode == "expo" else 0)  # actor input = [x, W features (, base action)]
        FlashSAC.__init__(self, vec_dim + self.feat_dim + extra, priv_dim, act_dim, num_envs, total_updates, device, cfg,
                          seed)
        self.world = DirModel(vec_dim + self.feat_dim).to(device)
        with torch.no_grad():  # near-source is rare: start with a confident "not near" so the base never declares early
            self.world.net[-1].bias[2] = -4.0
        # edit range per action dim: beta for motion (and height); the declare dim can be flipped by the edit
        self.beta_vec = torch.tensor([beta] * (act_dim - 1) + [1.0], device=device)
        self.act_mode, self.sel = act_mode, sel
        if sel == "student":
            assert mode == "expo"
            self.qs = StudentQ(vec_dim + self.feat_dim + WF + act_dim).to(device)
            self.opt_qs = torch.optim.Adam(self.qs.parameters(), lr=3e-4)
        self.opt_w = torch.optim.Adam(self.world.parameters(), lr=3e-4)

    def _critic_obs_dim(self, obs_dim):
        return obs_dim - (self.act_dim if self.mode == "expo" else 0)  # the critic reads [x, W features]

    # ---- base actions and candidates
    def base_action(self, ang, near_logit):
        """Pursuit rule: turn towards the direction (one step at w_max), speed by cos, mid height, declare by W's near
        probability (2 p - 1)."""
        return pursuit(ang, near_logit, self.w_turn, self.active_height)

    def edit(self, xw, base, deterministic=False):
        """Edited actions for actor input [xw, base]; returns (action, log-prob of the edit)."""
        mean, std = self.actor.mean_std(torch.cat([xw, base], 1), training=False)
        raw = mean if deterministic else mean + std * torch.randn_like(mean)
        return (base + self.beta_vec * torch.tanh(raw)).clamp(-1, 1)

    def candidates(self, xw, mu, kappa, near_logit, n):
        """(B, 2n, A) base and edited actions for n directions: W's mean and n - 1 samples."""
        B = len(mu)
        ang = torch.distributions.VonMises(mu, kappa.clamp(min=1e-3)).sample((n - 1,)).T if n > 1 else mu[:, None][:, :0]
        ang = torch.cat([mu[:, None], ang], 1)  # (B, n)
        base = self.base_action(ang.reshape(-1), near_logit[:, None].expand(-1, n).reshape(-1)).view(B, n, -1)
        xr = xw[:, None].expand(-1, n, -1).reshape(B * n, -1)
        edited = self.edit(xr, base.view(B * n, -1)).view(B, n, -1)
        return torch.cat([base, edited], 1)

    def select(self, critic, xw, priv, cands):
        """The candidate with the highest min-ensemble value."""
        B, K, A = cands.shape
        obs = torch.cat([xw, priv], 1)[:, None].expand(-1, K, -1).reshape(B * K, -1)
        q, _ = critic(obs, cands.reshape(B * K, A), training=False)
        q = torch.minimum(q[0], q[1]).view(B, K)
        return cands[torch.arange(B, device=cands.device), q.argmax(1)]

    def select_student(self, xw, cands):
        B, K, A = cands.shape
        q = self.qs(xw[:, None].expand(-1, K, -1), cands)
        return cands[torch.arange(B, device=cands.device), q.argmax(1)]

    # ---- acting
    @torch.no_grad()
    def act(self, obs, priv=None, deterministic=False):
        x = self.features(obs)
        mu, kappa, nl = self.world(x)
        xw = torch.cat([x, wfeat(mu, kappa, nl)], 1)
        if self.mode == "obs":
            return FlashSAC.act(self, xw, deterministic)
        if self.sel == "student" and (deterministic or self.act_mode == "student"):
            if deterministic:
                cands = grid_candidates(lambda x, b: self.edit(x, b, deterministic=True), self.base_action, xw, mu, nl)
            else:
                cands = self.candidates(xw, mu, kappa, nl, self.n_samples)
            return self.select_student(xw, cands)
        if deterministic or priv is None:
            return self.edit(xw, self.base_action(mu, nl), deterministic=True)
        if self.act_mode == "policy":  # roll out the evaluated policy family: a direction from W plus a sampled edit
            ang = torch.distributions.VonMises(mu, kappa.clamp(min=1e-3)).sample()
            return self.edit(xw, self.base_action(ang, nl))
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.cfg.use_amp):
            return self.select(self.critic, xw, priv, self.candidates(xw, mu, kappa, nl, self.n_samples)).float()

    # ---- learning
    def update(self):
        c = self.cfg
        b = self.buffer.sample(c.batch_size, c.n_step, c.gamma, self.gen, c.reservoir_batch_frac)
        b["rew"] = self.scale_reward(b["rew"])
        B = len(b["obs"])
        img_all = random_shift(torch.cat([b["img"], b["next_img"]]), gen=self.gen)
        vec_all = torch.cat([b["obs"], b["next_obs"]])
        priv_all = torch.cat([b["priv"], b["next_priv"]])
        with torch.autocast("cuda", dtype=torch.float16, enabled=c.use_amp):
            f_all = self.enc(img_all)
            with torch.no_grad():
                ft_all = self.enc_t(img_all)
        x_det = torch.cat([vec_all, f_all.detach().float()], 1)
        # world model: supervised on the privileged labels (training only)
        lab = priv_all[:, -LABELS:].float()
        mu, kappa, nl = self.world(x_det)
        w_loss = (vm_nll(mu, kappa, torch.atan2(lab[:, 1], lab[:, 0])).mean()
                  + F.binary_cross_entropy_with_logits(nl, lab[:, 2]))
        self.opt_w.zero_grad(set_to_none=True)
        w_loss.backward()
        self.opt_w.step()
        with torch.no_grad():
            mu, kappa, nl = self.world(x_det)
            wf = wfeat(mu, kappa, nl)
            cos = torch.cos(mu - torch.atan2(lab[:, 1], lab[:, 0])).mean().item()
        info = {"world_loss": w_loss.item(), "world_cos": cos, "world_kappa": kappa.median().item()}
        xw_det = torch.cat([x_det, wf], 1)
        xw_grad = torch.cat([vec_all, f_all.float(), wf], 1)
        xw_tgt = torch.cat([vec_all, ft_all.float(), wf], 1)
        w_next = (mu[B:], kappa[B:], nl[B:])
        if self.updates % c.actor_update_period == 0:
            info.update(self._actor_step_w(xw_det, priv_all, b, mu, kappa, nl))
        info.update(self._critic_step_w(xw_det, xw_grad, xw_tgt, priv_all, b, w_next))
        if self.sel == "student":
            info.update(self._student_q_step(xw_det[:B], priv_all[:B], b["act"], mu[:B], kappa[:B], nl[:B]))
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.critic.parameters()), c.tau)
            torch._foreach_lerp_(list(self.enc_t.parameters()), list(self.enc.parameters()), c.tau)
        for s in self.scheds:
            s.step()
        self.updates += 1
        return info

    def _actor_step_w(self, xw_all, priv_all, b, mu, kappa, nl):
        if self.mode == "obs":
            return DepthFlashSAC._actor_step(self, xw_all, priv_all, b)
        c = self.cfg
        B = len(b["obs"])
        with torch.no_grad():
            ang = torch.distributions.VonMises(mu[:B], kappa[:B].clamp(min=1e-3)).sample()
            base = self.base_action(ang, nl[:B])
        with torch.autocast("cuda", dtype=torch.float16, enabled=c.use_amp):
            mean, std = self.actor.mean_std(torch.cat([xw_all[:B], base], 1), training=True)
            dist = torch.distributions.Normal(mean, std)
            raw = dist.rsample()
            logp = (dist.log_prob(raw) - tanh_log_det(raw)).sum(1)
            a = (base + self.beta_vec * torch.tanh(raw)).clamp(-1, 1)
            self.critic.requires_grad_(False)
            qs, _ = self.critic(torch.cat([xw_all[:B], priv_all[:B]], 1), a, training=False)
            self.critic.requires_grad_(True)
            q = torch.minimum(qs[0], qs[1])
            temp = self.log_temp.exp().detach()
            loss = (logp * temp - q).mean()
        self.opt_a.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.opt_a)
        self.scaler.update()
        normalize_all(self.actor)
        entropy = -logp.detach().float().mean()
        t_loss = self.log_temp.exp() * (entropy - self.target_entropy)
        self.opt_t.zero_grad(set_to_none=True)
        t_loss.backward()
        self.opt_t.step()
        return {"actor_loss": loss.item(), "entropy": entropy.item(), "temp": self.log_temp.exp().item()}

    def _student_q_step(self, xw, priv, act, mu, kappa, nl):
        """Q_s on the buffer action, one sampled candidate and one grid candidate per state, regressed to the
        privileged critic's value of the same action."""
        B = len(xw)
        ar = torch.arange(B, device=xw.device)
        with torch.no_grad():
            c1 = self.candidates(xw, mu, kappa, nl, 2)
            c1 = c1[ar, torch.randint(c1.shape[1], (B,), device=xw.device)]
            c2 = grid_candidates(lambda x, b_: self.edit(x, b_, deterministic=True), self.base_action, xw, mu, nl)
            c2 = c2[ar, torch.randint(c2.shape[1], (B,), device=xw.device)]
            acts = torch.cat([act.float(), c1, c2])
            obs = torch.cat([xw, priv], 1).repeat(3, 1)
            q, _ = self.critic(obs, acts, training=False)
            tgt = torch.minimum(q[0], q[1]).float()
        pred = self.qs(xw.repeat(3, 1), acts)
        loss = F.mse_loss(pred, tgt)
        self.opt_qs.zero_grad(set_to_none=True)
        loss.backward()
        self.opt_qs.step()
        return {"qs_loss": loss.item(), "qs_r2": 1 - loss.item() / tgt.var().clamp(min=1e-6).item()}

    def _critic_step_w(self, x_det, x_grad, x_tgt, priv_all, b, w_next):
        if self.mode == "obs":
            return DepthFlashSAC._critic_step(self, x_det, x_grad, x_tgt, priv_all, b)
        c = self.cfg
        B = len(b["obs"])
        with torch.autocast("cuda", dtype=torch.float16, enabled=c.use_amp):
            with torch.no_grad():  # on-the-fly next action from the target critic; no entropy term (EXPO)
                na = self.select(self.target, x_tgt[B:], priv_all[B:],
                                 self.candidates(x_det[B:], *w_next, self.n_samples)).float()
                act_all = torch.cat([b["act"], na])
                tq, tlogp = self.target(torch.cat([x_tgt, priv_all], 1), act_all, training=True)
                nq, nlp = tq.chunk(2, dim=1)[1], tlogp.chunk(2, dim=1)[1]
                sel = nlp.gather(0, nq.argmin(0)[None, :, None].expand(1, -1, nlp.shape[-1]))[0].float()
                target = self._categorical_target(sel, b["rew"], b["done"], torch.zeros(B, device=self.device))
            _, plogp = self.critic(torch.cat([x_grad, priv_all], 1), act_all, training=True)
            loss = -(target.unsqueeze(0) * plogp.chunk(2, dim=1)[0]).sum(-1).mean()
        self.opt_c.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.opt_c)
        self.scaler.update()
        normalize_all(self.critic)
        return {"critic_loss": loss.item()}

    # ---- checkpoints
    def state_dict(self):
        sd = super().state_dict()
        sd.update(world=self.world.state_dict(), opt_w=self.opt_w.state_dict())
        if self.sel == "student":
            sd.update(qs=self.qs.state_dict(), opt_qs=self.opt_qs.state_dict())
        return sd

    def load_state_dict(self, sd):
        super().load_state_dict(sd)
        self.world.load_state_dict(sd["world"])
        self.opt_w.load_state_dict(sd["opt_w"])
        if self.sel == "student":
            self.qs.load_state_dict(sd["qs"])
            self.opt_qs.load_state_dict(sd["opt_qs"])

    def policy_state(self):
        return {"algo": "world_dir", "mode": self.mode, "beta": self.beta, "beta_vec": self.beta_vec.tolist(), "w_turn": self.w_turn,
                "active_height": self.active_height, "actor": self.actor.state_dict(), "enc": self.enc.state_dict(),
                "world": self.world.state_dict(), "vec_dim": self.vec_dim, "img_shape": self.img_shape,
                "feat_dim": self.feat_dim, "sel": self.sel,
                **({"qs": self.qs.state_dict()} if self.sel == "student" else {})}


class WorldDirPolicy:
    """Evaluation policy (gas + depth only): W's features + the actor; for expo, W's mean direction's base action plus
    the mean edit."""

    def __init__(self, p, cfg, act_dim, device):
        from odorsim.rl.flashsac import Actor
        from odorsim.rl.flashsac_depth import DepthEncoder
        self.vec_dim, self.img_shape = p["vec_dim"], tuple(p["img_shape"])
        self.agent = type("A", (), {})()
        self.enc = DepthEncoder(self.img_shape[0], p["feat_dim"]).to(device)
        self.enc.load_state_dict(p["enc"])
        self.world = DirModel(self.vec_dim + p["feat_dim"]).to(device)
        self.world.load_state_dict(p["world"])
        extra = WF + (act_dim if p["mode"] == "expo" else 0)
        self.actor = Actor(self.vec_dim + p["feat_dim"] + extra, cfg["actor_hidden"], act_dim, cfg["actor_blocks"]).to(device)
        self.actor.load_state_dict(p["actor"])
        self.qs = None
        if p.get("sel") == "student":
            self.qs = StudentQ(self.vec_dim + p["feat_dim"] + WF + act_dim).to(device)
            self.qs.load_state_dict(p["qs"])
            self.qs.eval()
        for m in (self.enc, self.world, self.actor):
            m.eval()
        self.p = p

    @torch.no_grad()
    def __call__(self, obs):
        H, W = self.img_shape
        vec = obs[:, :self.vec_dim]
        img = (obs[:, self.vec_dim:] * 255.0).round().to(torch.uint8).view(-1, H, W)
        x = torch.cat([vec, self.enc(img)], 1)
        mu, kappa, nl = self.world(x)
        xw = torch.cat([x, wfeat(mu, kappa, nl)], 1)
        if self.p["mode"] == "obs":
            return torch.tanh(self.actor.mean_std(xw, training=False)[0])
        p = self.p
        bv = torch.tensor(p["beta_vec"], device=mu.device)

        def base_fn(ang, n):
            return pursuit(ang, n, p["w_turn"], p["active_height"])

        def edit_fn(x, b):
            return (b + bv * torch.tanh(self.actor.mean_std(torch.cat([x, b], 1), training=False)[0])).clamp(-1, 1)

        if self.qs is not None:  # EXPO's on-the-fly selection with the unprivileged critic, deterministic candidates
            cands = grid_candidates(edit_fn, base_fn, xw, mu, nl)
            q = self.qs(xw[:, None].expand(-1, cands.shape[1], -1), cands)
            return cands[torch.arange(len(mu), device=mu.device), q.argmax(1)]
        return edit_fn(xw, base_fn(mu, nl))
