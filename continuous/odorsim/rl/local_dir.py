"""Local next-step direction model + EXPO-style editing on top of DepthFlashSAC (results/README Section 12).

The source direction itself is not predictable from local observations on new scenes (Section 12, offline benchmark:
cos 0.25-0.36 even with the teacher's 3x3 patch). What the policy needs is different: given what the robot can
observe now, which way is best to step next. The model N reads the actor's input x = [vector obs, depth features]
(gas + depth only) and outputs, for K directions in the robot's frame, the value of stepping that way,
N_k(x) ~ E[Q_priv(s, a_k) | x], plus a near-source logit. a_k is the pursuit base action of direction k (turn
towards it, speed by cos, mid height, declare by the near head) with the current mean edit. The labels come from the
privileged critic (it knows the field); their regression onto the student's input is the value of each direction
given only what the student knows, so N needs no privileged input at test time.

Policy: a direction from softmax over N's standardized values (Gumbel sampling in training, argmax at evaluation),
its pursuit base action, plus a Gaussian edit of at most +-beta per motion dim from the actor, which reads
[x, N's features, base action] (EXPO, Dong et al. 2026: base + edit). Rollouts and evaluation use the same policy family
(no privileged action selection). The critic reads [x, privileged state] as in every asymmetric FlashSAC row.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from odorsim.rl.flashsac import Actor, FlashSAC, normalize_all, tanh_log_det
from odorsim.rl.flashsac_depth import DepthEncoder, DepthFlashSAC, random_shift
from odorsim.rl.world_dir import LABELS, pursuit


class LocalDirModel(nn.Module):
    def __init__(self, d_in, k, hidden=512):
        super().__init__()
        self.k = k
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                 nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, k + 1))
        with torch.no_grad():  # near-source is rare: start with a confident "not near" so the base never declares early
            self.net[-1].bias[k] = -4.0

    def forward(self, x):
        out = self.net(x)
        return out[:, :self.k], out[:, self.k]


def standardize(q):
    return (q - q.mean(1, keepdim=True)) / (q.std(1, keepdim=True) + 1e-3)


def nfeat(q, nl):
    """N's features for the actor: standardized direction values and the near probability."""
    return torch.cat([standardize(q), torch.sigmoid(nl)[:, None]], 1)


class LocalDirFlashSAC(DepthFlashSAC):
    def __init__(self, vec_dim, img_shape, priv_dim, act_dim, num_envs, total_updates, device, cfg, seed=0, k=8,
                 beta=0.5, temp=0.5, w_turn=1.0, active_height=True, sel="value", base_mode="pursuit", feat=True):
        """Ablations (Section 13): sel="random" picks the direction uniformly (N still trained and shown to the actor);
        base_mode="none" drops the base action (the actor acts over the full range, reading N's features; N's targets
        are then the critic's value of each pursuit base alone); feat=False hides N's features from the actor; temp <= 0
        picks the argmax direction in training too."""
        self.k, self.beta, self.dir_temp, self.w_turn, self.active_height = k, beta, temp, w_turn, active_height
        self.sel, self.base_mode, self.feat = sel, base_mode, feat
        self.vec_dim, self.img_shape, self.feat_dim = vec_dim, tuple(img_shape), 64
        self.teacher, self.bc_coef, self.bc_frac, self.total_updates = False, 0.0, 0.0, total_updates
        self.aux_dims, self.aux_coef, self.scene_classes, self.adv_coef = (), 0.0, 0, 0.0
        self.nf = k + 1
        FlashSAC.__init__(self, vec_dim + self.feat_dim + self.nf + act_dim, priv_dim, act_dim, num_envs, total_updates,
                          device, cfg, seed)
        self.world = LocalDirModel(vec_dim + self.feat_dim, k).to(device)
        self.opt_w = torch.optim.Adam(self.world.parameters(), lr=3e-4)
        self.theta = torch.arange(k, device=device) * (2 * math.pi / k)
        self.theta = torch.remainder(self.theta + math.pi, 2 * math.pi) - math.pi  # 0 = straight ahead
        # edit range per action dim: beta for motion (and height); the declare dim can be flipped by the edit
        self.beta_vec = torch.tensor([beta] * (act_dim - 1) + [1.0], device=device)
        if base_mode == "none":
            self.beta_vec = torch.ones(act_dim, device=device)

    def nf_in(self, q, nl):
        f = nfeat(q, nl)
        return f if self.feat else torch.zeros_like(f)

    def _critic_obs_dim(self, obs_dim):
        return obs_dim - self.nf - self.act_dim  # the critic reads [x, priv] only, so N's labels do not feed back

    # ---- policy pieces
    def base_action(self, k_idx, nl):
        b = pursuit(self.theta[k_idx], nl, self.w_turn, self.active_height)
        return torch.zeros_like(b) if self.base_mode == "none" else b

    def all_bases(self, nl):
        """(B, K, A): the pursuit base action of every direction."""
        B = len(nl)
        th = self.theta[None].expand(B, -1).reshape(-1)
        return pursuit(th, nl[:, None].expand(-1, self.k).reshape(-1), self.w_turn, self.active_height).view(B, self.k, -1)

    def choose(self, q, deterministic):
        if self.sel == "random":
            return torch.randint(0, self.k, (len(q),), device=q.device)
        if deterministic or self.dir_temp <= 0:
            return q.argmax(1)
        g = -torch.log(-torch.log(torch.rand_like(q).clamp(1e-6, 1 - 1e-6)))
        return (standardize(q) / self.dir_temp + g).argmax(1)

    def edit_dist(self, xn, base, training=False):
        return self.actor.mean_std(torch.cat([xn, base], 1), training=training)

    def apply_edit(self, base, raw):
        return (base + self.beta_vec * torch.tanh(raw)).clamp(-1, 1)

    # ---- acting
    @torch.no_grad()
    def act(self, obs, priv=None, deterministic=False):
        x = self.features(obs)
        q, nl = self.world(x)
        xn = torch.cat([x, self.nf_in(q, nl)], 1)
        base = self.base_action(self.choose(q, deterministic), nl)
        mean, std = self.edit_dist(xn, base)
        if deterministic:
            return self.apply_edit(base, mean)
        if self.noise_count == 0 or self.noise_count >= self.noise_n:  # FlashSAC's temporally held exploration noise
            self.noise = torch.randn_like(mean)
            u = torch.rand((), device=self.device, generator=self.gen)
            self.noise_n = int(torch.argmax((u < self.zeta_cdf).int()).item()) + 1
            self.noise_count = 0
        self.noise_count += 1
        return self.apply_edit(base, mean + std * self.noise)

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
        info = self._world_step(x_det[:B], priv_all[:B])
        with torch.no_grad():
            q, nl = self.world(x_det)
            xn = torch.cat([x_det, self.nf_in(q, nl)], 1)
            k_all = self.choose(q, deterministic=False)
            base_all = self.base_action(k_all, nl)
        if self.updates % c.actor_update_period == 0:
            info.update(self._actor_step_l(xn[:B], base_all[:B], x_det[:B], priv_all[:B]))
        info.update(self._critic_step_l(xn[B:], base_all[B:], torch.cat([vec_all, f_all.float()], 1),
                                        torch.cat([vec_all, ft_all.float()], 1), priv_all, b))
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.critic.parameters()), c.tau)
            torch._foreach_lerp_(list(self.enc_t.parameters()), list(self.enc.parameters()), c.tau)
        for s in self.scheds:
            s.step()
        self.updates += 1
        return info

    def _world_step(self, x, priv):
        """N_k regressed to the privileged critic's min-ensemble value of direction k's base + mean edit; the near head
        to the privileged near label."""
        B, K = len(x), self.k
        with torch.no_grad():
            q_cur, nl_cur = self.world(x)
            xn = torch.cat([x, self.nf_in(q_cur, nl_cur)], 1)
            bases = self.all_bases(nl_cur)  # (B, K, A)
            if self.base_mode == "none":  # no edit around a base: each direction's pursuit action alone
                acts = bases.reshape(B * K, -1)
            else:
                xr = xn[:, None].expand(-1, K, -1).reshape(B * K, -1)
                mean, _ = self.edit_dist(xr, bases.reshape(B * K, -1))
                acts = self.apply_edit(bases.reshape(B * K, -1), mean)
            obs = torch.cat([x, priv], 1)[:, None].expand(-1, K, -1).reshape(B * K, -1)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.cfg.use_amp):
                qv, _ = self.critic(obs, acts, training=False)
            tgt = torch.minimum(qv[0], qv[1]).float().view(B, K)
        q, nl = self.world(x)
        near = priv[:, -1].float()
        v_loss = F.mse_loss(q, tgt)
        loss = v_loss + F.binary_cross_entropy_with_logits(nl, near)
        self.opt_w.zero_grad(set_to_none=True)
        loss.backward()
        self.opt_w.step()
        with torch.no_grad():
            best = tgt.argmax(1)
            pick = q.argmax(1)
            regret = (tgt.max(1).values - tgt.gather(1, pick[:, None])[:, 0]).mean()
            spread = (tgt.max(1).values - tgt.min(1).values).mean()
        return {"ldir_loss": v_loss.item(), "ldir_r2": 1 - v_loss.item() / tgt.var().clamp(min=1e-6).item(),
                "ldir_top1": (best == pick).float().mean().item(), "ldir_regret": regret.item(),
                "ldir_spread": spread.item()}

    def _actor_step_l(self, xn, base, x, priv):
        c = self.cfg
        with torch.autocast("cuda", dtype=torch.float16, enabled=c.use_amp):
            mean, std = self.edit_dist(xn, base, training=True)
            dist = torch.distributions.Normal(mean, std)
            raw = dist.rsample()
            logp = (dist.log_prob(raw) - tanh_log_det(raw)).sum(1)
            a = self.apply_edit(base, raw)
            self.critic.requires_grad_(False)
            qs, _ = self.critic(torch.cat([x, priv], 1), a, training=False)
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

    def _critic_step_l(self, xn_next, base_next, x_grad, x_tgt, priv_all, b):
        c = self.cfg
        B = len(b["obs"])
        with torch.autocast("cuda", dtype=torch.float16, enabled=c.use_amp):
            with torch.no_grad():  # SAC target: the next action from the policy (sampled direction + sampled edit)
                mean, std = self.edit_dist(xn_next, base_next)
                raw = mean + std * torch.randn_like(mean)
                nlogp = (torch.distributions.Normal(mean, std).log_prob(raw) - tanh_log_det(raw)).sum(1)
                na = self.apply_edit(base_next, raw)
                ent = self.log_temp.exp() * nlogp
                act_all = torch.cat([b["act"], na.to(b["act"].dtype)])
                tq, tlogp = self.target(torch.cat([x_tgt, priv_all], 1), act_all, training=True)
                nq, nlp = tq.chunk(2, dim=1)[1], tlogp.chunk(2, dim=1)[1]
                sel = nlp.gather(0, nq.argmin(0)[None, :, None].expand(1, -1, nlp.shape[-1]))[0].float()
                target = self._categorical_target(sel, b["rew"], b["done"], ent.float())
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
        return sd

    def load_state_dict(self, sd):
        super().load_state_dict(sd)
        self.world.load_state_dict(sd["world"])
        self.opt_w.load_state_dict(sd["opt_w"])

    def policy_state(self):
        return {"algo": "local_dir", "k": self.k, "beta_vec": self.beta_vec.tolist(), "w_turn": self.w_turn,
                "sel": self.sel, "base_mode": self.base_mode, "feat": self.feat,
                "active_height": self.active_height, "actor": self.actor.state_dict(), "enc": self.enc.state_dict(),
                "world": self.world.state_dict(), "vec_dim": self.vec_dim, "img_shape": self.img_shape,
                "feat_dim": self.feat_dim}


class LocalDirPolicy:
    """Evaluation policy (gas + depth only): the direction with the highest N value, its pursuit base action, plus the
    mean edit."""

    def __init__(self, p, cfg, act_dim, device):
        self.vec_dim, self.img_shape, self.p = p["vec_dim"], tuple(p["img_shape"]), p
        k = p["k"]
        self.enc = DepthEncoder(self.img_shape[0], p["feat_dim"]).to(device)
        self.enc.load_state_dict(p["enc"])
        self.world = LocalDirModel(self.vec_dim + p["feat_dim"], k).to(device)
        self.world.load_state_dict(p["world"])
        self.actor = Actor(self.vec_dim + p["feat_dim"] + k + 1 + act_dim, cfg["actor_hidden"], act_dim,
                           cfg["actor_blocks"]).to(device)
        self.actor.load_state_dict(p["actor"])
        for m in (self.enc, self.world, self.actor):
            m.eval()
        th = torch.arange(k, device=device) * (2 * math.pi / k)
        self.theta = torch.remainder(th + math.pi, 2 * math.pi) - math.pi
        self.bv = torch.tensor(p["beta_vec"], device=device)

    @torch.no_grad()
    def __call__(self, obs):
        H, W = self.img_shape
        vec = obs[:, :self.vec_dim]
        img = (obs[:, self.vec_dim:] * 255.0).round().to(torch.uint8).view(-1, H, W)
        x = torch.cat([vec, self.enc(img)], 1)
        q, nl = self.world(x)
        p = self.p
        k_idx = torch.randint(0, p["k"], (len(q),), device=q.device) if p.get("sel") == "random" else q.argmax(1)
        base = pursuit(self.theta[k_idx], nl, p["w_turn"], p["active_height"])
        if p.get("base_mode") == "none":
            base = torch.zeros_like(base)
        f = nfeat(q, nl) if p.get("feat", True) else torch.zeros(len(q), p["k"] + 1, device=q.device)
        mean, _ = self.actor.mean_std(torch.cat([x, f, base], 1), training=False)
        return (base + self.bv * torch.tanh(mean)).clamp(-1, 1)
