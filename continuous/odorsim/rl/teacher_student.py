"""Teacher-student methods on stage B (depth): a privileged FlashSAC teacher and four ways to get a deployable student.

Privileged input e (env.gas_patch, optionally + the geodesic distance): the gas around the agent in 3D, now and a few
seconds ahead. The critic always sees e (it is stored with the other critic-only features in the replay buffer's
`priv`, after env.privileged()'s 6 features); actors see it only as stated below.

- Teacher (TSFlashSAC, mode "teacher"): actor(vec, depth features, z), z = mu(e) a small encoder trained through the
  actor loss (RMA's environment-factor encoder; Lee et al. 2020's privileged latent).
- DAgger (Lee et al. 2020, arXiv:2010.11251) and RMA (Kumar et al. 2021, arXiv:2107.04034): Distiller. The student
  is an adaptation module phi(vec, depth features) -> z_hat feeding the teacher's actor; it acts on its own rollouts
  and the teacher labels every visited state. DAgger trains phi, the actor and the depth encoder on
  |a_student - a_teacher|^2 + |z_hat - z|^2; RMA trains phi only on |z_hat - z|^2 (the policy stays the teacher's).
- A-RMA (Kumar et al. 2022, arXiv:2205.15299): TSFlashSAC, mode "student": the RMA student's actor is fine-tuned with
  RL on z_hat = phi(...) (phi frozen); critic, target, depth encoder, temperature and reward scale come from the
  teacher.
- AACD (Akinola et al. 2024, arXiv:2408.06506): TSFlashSAC, mode "plain": an actor on (vec, depth features) from
  random init, with the teacher's privileged critic (and its depth encoder, temperature and reward scale) as the
  starting point of the critic, which keeps training.
The deployable policies (DAgger / RMA / A-RMA: StudentPolicy; AACD: flashsac_depth.DepthActorPolicy) see gas + depth
only, as every row of the overall table.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from odorsim.rl.flashsac import Actor, FlashSACConfig, normalize_all, tanh_log_det
from odorsim.rl.flashsac_depth import DepthEncoder, DepthFlashSAC, random_shift

PRIV_BASE = 6  # env.privileged() features before e in `priv`
# privileged sets e (--priv): env.gas_patch arguments, + geodesic distance / 10 for *_dist. gas_now / gas_local drop
# what the student cannot infer from its own readings (the future field; the far patch) to shrink the imitation gap.
PRIV_SETS = {"gas": dict(), "gas_dist": dict(), "gas_now": dict(future=None),
             "gas_local": dict(size=3, spacing=0.5, future=None)}


def priv_features(env, priv):
    """The teacher's privileged e for the --priv set `priv` (see PRIV_SETS), from the env's current state."""
    e = [env.gas_patch(**PRIV_SETS[priv])]
    if priv.endswith("_dist"):
        e.append(env.privileged()[:, 5:6])  # geodesic / 10
    return torch.cat(e, 1)


class MLP(nn.Module):
    def __init__(self, i, hidden, o, layers=2):
        super().__init__()
        dims = [i] + [hidden] * layers
        self.body = nn.Sequential(*[m for a, b in zip(dims[:-1], dims[1:]) for m in (nn.Linear(a, b), nn.LayerNorm(b),
                                                                                   nn.ELU())])
        self.out = nn.Linear(dims[-1], o)

    def forward(self, x):
        return torch.tanh(self.out(self.body(x)))  # latents in [-1, 1], as RMA's bounded extrinsics


class TSFlashSAC(DepthFlashSAC):
    """mode "teacher": actor(vec, f, mu(e)); "student": actor(vec, f, phi(vec, f)) with phi frozen (A-RMA);
    "plain": actor(vec, f) (AACD). The critic input is (vec, f, priv) in every mode, priv = [6 base | e].
    guide (a Teacher): kickstarting (Schmitt et al. 2018), the actor loss adds bc_weight() * |tanh(mean) - teacher|^2
    on the replay batch, the teacher acting on the stored e; bc_coef * (1 - updates / (bc_frac * total)), as the
    stage A teacher arm."""

    def __init__(self, vec_dim, img_shape, priv_dim, act_dim, num_envs, total_updates, device, cfg=FlashSACConfig(),
                 seed=0, feat_dim=64, mode="teacher", z_dim=16, e_dim=0, phi=None, guide=None, **kw):
        self.mode, self.z_dim, self.e_dim, self.phi_init = mode, z_dim, e_dim, phi
        self.guide = guide  # kickstarting: a frozen Teacher whose actions the actor loss regresses to (bc_weight)
        self.vec_dim, self.feat_dim = vec_dim, feat_dim
        extra = 0 if mode == "plain" else z_dim
        DepthFlashSAC.__init__(self, vec_dim, img_shape, priv_dim, act_dim, num_envs, total_updates, device, cfg, seed,
                               feat_dim, **kw)
        assert self.actor.norm0.weight.shape[0] == vec_dim + feat_dim + extra

    # FlashSAC builds the actor on obs_dim; DepthFlashSAC passes vec + feat, so widen it here for z
    def _build_extra(self):
        super()._build_extra()
        if self.mode != "plain":
            obs_dim = self.vec_dim + self.feat_dim + self.z_dim
            c = self.cfg
            self.actor = Actor(obs_dim, c.actor_hidden, self.act_dim, c.actor_blocks).to(self.device)
            normalize_all(self.actor)
            with torch.no_grad():
                self.actor.mean_b[-1] = c.declare_bias
        self.mu = MLP(self.e_dim, 256, self.z_dim).to(self.device) if self.mode == "teacher" else None
        self.phi = None
        if self.mode == "student":
            self.phi = self.phi_init.to(self.device)
            self.phi.requires_grad_(False)

    def _critic_obs_dim(self, obs_dim):
        return self.vec_dim + self.feat_dim

    def bc_weight(self):
        if self.guide is None:
            return 0.0
        return self.bc_coef * max(0.0, 1.0 - self.updates / max(1.0, self.bc_frac * self.total_updates))

    def _actor_params(self):
        return list(self.actor.parameters()) + (list(self.mu.parameters()) if self.mu is not None else [])

    def actor_input(self, vec, f, priv):
        if self.mode == "teacher":
            return torch.cat([vec, f, self.mu(priv[:, PRIV_BASE:])], 1)
        if self.mode == "student":
            with torch.no_grad():
                return torch.cat([vec, f, self.phi(torch.cat([vec, f], 1))], 1)
        return torch.cat([vec, f], 1)

    @torch.no_grad()
    def act(self, obs, priv=None, deterministic=False):
        vec, img = self.split(obs)
        x = self.actor_input(vec, self.enc(img), priv)
        return super(DepthFlashSAC, self).act(x, deterministic)

    def update(self):
        c = self.cfg
        b = self.buffer.sample(c.batch_size, c.n_step, c.gamma, self.gen, c.reservoir_batch_frac)
        b["rew"] = self.scale_reward(b["rew"])
        img_all = random_shift(torch.cat([b["img"], b["next_img"]]), gen=self.gen)
        vec_all = torch.cat([b["obs"], b["next_obs"]])
        priv_all = torch.cat([b["priv"], b["next_priv"]])
        info = {}
        with torch.autocast("cuda", dtype=torch.float16, enabled=c.use_amp):
            f_all = self.enc(img_all)
            with torch.no_grad():
                ft_all = self.enc_t(img_all)
        fd = f_all.detach().float()
        if self.bc_weight() > 0:
            b["teacher"] = self.guide.label(b["obs"], b["img"], b["priv"][:, PRIV_BASE:])[0]
        if self.updates % c.actor_update_period == 0:
            info.update(self._actor_step(vec_all, fd, priv_all, b))
        info.update(self._critic_step2(vec_all, fd, f_all.float(), ft_all.float(), priv_all, b))
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.critic.parameters()), c.tau)
            torch._foreach_lerp_(list(self.enc_t.parameters()), list(self.enc.parameters()), c.tau)
        for s in self.scheds:
            s.step()
        self.updates += 1
        return info

    def _actor_step(self, vec_all, fd, priv_all, b):
        c = self.cfg
        B = len(b["obs"])
        with torch.autocast("cuda", dtype=torch.float16, enabled=c.use_amp):
            x_all = self.actor_input(vec_all, fd, priv_all)
            mean_all, std_all = self.actor.mean_std(x_all, training=True)
            mean, std = mean_all[:B], std_all[:B]
            dist = torch.distributions.Normal(mean, std)
            raw = dist.rsample()
            logp = (dist.log_prob(raw) - tanh_log_det(raw)).sum(1)
            a = torch.tanh(raw)
            self.critic.requires_grad_(False)
            qs, _ = self.critic(torch.cat([vec_all[:B], fd[:B], priv_all[:B]], 1), a, training=False)
            self.critic.requires_grad_(True)
            q = torch.minimum(qs[0], qs[1])
            temp = self.log_temp.exp().detach()
            loss = (logp * temp - q).mean()
            w_bc = self.bc_weight()
            bc = ((torch.tanh(mean) - b["teacher"]) ** 2).sum(1).mean() if w_bc > 0 else torch.zeros((), device=self.device)
            loss = loss + w_bc * bc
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
        return {"actor_loss": loss.item(), "entropy": entropy.item(), "temp": self.log_temp.exp().item(),
                "bc_loss": bc.item(), "bc_weight": w_bc}

    def _critic_step2(self, vec_all, fd, fg, ft, priv_all, b):
        c = self.cfg
        B = len(b["obs"])
        with torch.autocast("cuda", dtype=torch.float16, enabled=c.use_amp):
            with torch.no_grad():
                na, nlogp = self.actor(self.actor_input(vec_all[B:], fd[B:], priv_all[B:]), training=False)
                ent = self.log_temp.exp() * nlogp
                act_all = torch.cat([b["act"], na])
                tq, tlogp = self.target(torch.cat([vec_all, ft, priv_all], 1), act_all, training=True)
                nq, nlp = tq.chunk(2, dim=1)[1], tlogp.chunk(2, dim=1)[1]
                sel = nlp.gather(0, nq.argmin(0)[None, :, None].expand(1, -1, nlp.shape[-1]))[0].float()
                target = self._categorical_target(sel, b["rew"], b["done"], ent.float())
            _, plogp = self.critic(torch.cat([vec_all, fg, priv_all], 1), act_all, training=True)
            loss = -(target.unsqueeze(0) * plogp.chunk(2, dim=1)[0]).sum(-1).mean()
        self.opt_c.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.opt_c)
        self.scaler.update()
        normalize_all(self.critic)
        return {"critic_loss": loss.item()}

    def load_critic_from(self, sd):
        """AACD / A-RMA: start from a teacher's critic, target, depth encoder, temperature and reward scale."""
        for k in ("critic", "target", "enc", "enc_t"):
            getattr(self, k).load_state_dict(sd[k])
        with torch.no_grad():
            self.log_temp.copy_(sd["log_temp"])
        self.G_r_max, self.G_mean, self.G_var, self.G_count = [x.to(self.device) for x in sd["G"]]

    def state_dict(self):
        sd = super().state_dict()
        if self.mu is not None:
            sd["mu"] = self.mu.state_dict()
        if self.phi is not None:
            sd["phi"] = self.phi.state_dict()
        return sd

    def load_state_dict(self, sd):
        super().load_state_dict(sd)
        if self.mu is not None:
            self.mu.load_state_dict(sd["mu"])
        if self.phi is not None:
            self.phi.load_state_dict(sd["phi"])

    def policy_state(self):
        if self.mode == "plain":
            return super().policy_state()  # a standard flashsac_depth policy
        p = {"algo": "ts_" + self.mode, "actor": self.actor.state_dict(), "enc": self.enc.state_dict(),
             "vec_dim": self.vec_dim, "img_shape": self.img_shape, "feat_dim": self.feat_dim, "z_dim": self.z_dim}
        if self.mode == "teacher":
            p.update(mu=self.mu.state_dict(), e_dim=self.e_dim)
        else:
            p.update(phi=self.phi.state_dict())
        return p


def make_phi(vec_dim, feat_dim, z_dim, hidden=256):
    return MLP(vec_dim + feat_dim, hidden, z_dim, layers=3)


class Teacher:
    """A frozen teacher policy (policy_state() of mode "teacher"): labels states with its action and latent."""

    def __init__(self, p, cfg, act_dim, device):
        self.vec_dim, self.img_shape, self.z_dim = p["vec_dim"], tuple(p["img_shape"]), p["z_dim"]
        self.enc = DepthEncoder(self.img_shape[0], p["feat_dim"]).to(device)
        self.enc.load_state_dict(p["enc"])
        self.actor = Actor(self.vec_dim + p["feat_dim"] + self.z_dim, cfg["actor_hidden"], act_dim,
                           cfg["actor_blocks"]).to(device)
        self.actor.load_state_dict(p["actor"])
        self.mu = MLP(p["e_dim"], 256, self.z_dim).to(device)
        self.mu.load_state_dict(p["mu"])
        for m in (self.enc, self.actor, self.mu):
            m.eval()
            m.requires_grad_(False)

    @torch.no_grad()
    def label(self, vec, img, e):
        """(action in [-1, 1], z, depth features) for a batch of states."""
        f = self.enc(img)
        z = self.mu(e)
        mean, _ = self.actor.mean_std(torch.cat([vec, f, z], 1), training=False)
        return torch.tanh(mean), z, f


class Distiller:
    """DAgger (Lee et al. 2020) or RMA phase 2: a student = (depth encoder, phi, actor) initialised from the teacher
    (phi random), trained by supervision on its own rollouts. mode "dagger": loss on actions + latents, all student
    parts train; mode "rma": latent loss only, the encoder and actor stay the teacher's."""

    def __init__(self, teacher, vec_dim, act_dim, device, mode="dagger", lr=3e-4, latent_coef=1.0, seed=0):
        self.t, self.mode, self.device, self.latent_coef = teacher, mode, device, latent_coef
        self.vec_dim, self.img_shape, self.z_dim = vec_dim, teacher.img_shape, teacher.z_dim
        feat = teacher.enc.fc.out_features
        self.enc = copy.deepcopy(teacher.enc)
        self.actor = copy.deepcopy(teacher.actor)
        self.phi = make_phi(vec_dim, feat, self.z_dim).to(device)
        train = [self.phi] + ([self.enc, self.actor] if mode == "dagger" else [])
        for m in (self.enc, self.actor, self.phi):
            m.requires_grad_(m in train)
        self.opt = torch.optim.Adam([p for m in train for p in m.parameters()], lr=lr)
        self.gen = torch.Generator(device=device).manual_seed(seed + 23)
        self.updates = 0

    @torch.no_grad()
    def act(self, vec, img):
        f = self.enc(img)
        z = self.phi(torch.cat([vec, f], 1))
        return torch.tanh(self.actor.mean_std(torch.cat([vec, f, z], 1), training=False)[0])

    def update(self, vec, img, e):
        a_t, z_t, _ = self.t.label(vec, img, e)
        img_aug = random_shift(img, gen=self.gen) if self.mode == "dagger" else img.float()
        f = self.enc(img_aug)
        z = self.phi(torch.cat([vec, f], 1))
        lat = ((z - z_t) ** 2).sum(1).mean()
        loss = self.latent_coef * lat
        info = {"latent_loss": lat.item()}
        if self.mode == "dagger":
            mean, _ = self.actor.mean_std(torch.cat([vec, f, z], 1), training=True)
            act = ((torch.tanh(mean) - a_t) ** 2).sum(1).mean()
            loss = loss + act
            info["action_loss"] = act.item()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        if self.mode == "dagger":
            normalize_all(self.actor)
        self.updates += 1
        return info

    def policy_state(self):
        return {"algo": "ts_student", "actor": self.actor.state_dict(), "enc": self.enc.state_dict(),
                "phi": self.phi.state_dict(), "vec_dim": self.vec_dim, "img_shape": self.img_shape,
                "feat_dim": self.enc.fc.out_features, "z_dim": self.z_dim}

    def state_dict(self):
        return dict(enc=self.enc.state_dict(), actor=self.actor.state_dict(), phi=self.phi.state_dict(),
                    opt=self.opt.state_dict(), updates=self.updates)

    def load_state_dict(self, sd):
        for k in ("enc", "actor", "phi"):
            getattr(self, k).load_state_dict(sd[k])
        self.opt.load_state_dict(sd["opt"])
        self.updates = sd["updates"]


class StudentPolicy:
    """Evaluation wrapper for ts_student / ts_student (A-RMA) policies: obs (N, vec + H*W) -> action, gas + depth only."""

    def __init__(self, p, cfg, act_dim, device, stochastic=False):
        self.vec_dim, self.img_shape = p["vec_dim"], tuple(p["img_shape"])
        feat, z = p["feat_dim"], p["z_dim"]
        self.enc = DepthEncoder(self.img_shape[0], feat).to(device)
        self.enc.load_state_dict(p["enc"])
        self.phi = make_phi(self.vec_dim, feat, z).to(device)
        self.phi.load_state_dict(p["phi"])
        self.actor = Actor(self.vec_dim + feat + z, cfg["actor_hidden"], act_dim, cfg["actor_blocks"]).to(device)
        self.actor.load_state_dict(p["actor"])
        for m in (self.enc, self.phi, self.actor):
            m.eval()
        self.stochastic = stochastic

    @torch.no_grad()
    def __call__(self, obs):
        H, W = self.img_shape
        vec = obs[:, :self.vec_dim]
        img = (obs[:, self.vec_dim:] * 255.0).round().to(torch.uint8).view(-1, H, W)
        f = self.enc(img)
        x = torch.cat([vec, f, self.phi(torch.cat([vec, f], 1))], 1)
        mean, std = self.actor.mean_std(x, training=False)
        return torch.tanh(mean + std * torch.randn_like(mean)) if self.stochastic else torch.tanh(mean)
