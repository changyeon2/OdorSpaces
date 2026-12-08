"""FlashSAC with a depth image (stage B).

Observation = [vector (stage A without the range scan) | depth in [0, 1], flattened]. A small CNN
encodes the depth image; as in DrQ, the encoder is trained by the critic loss only, the actor sees
its features detached, the target critic has an EMA copy, and images get random +-4 px shifts in
updates. The replay buffer keeps the image as uint8.

Stage A transfer:
- init_from_stage_a(): copy the stage A actor / critic / target / temperature / reward scale; the
  input columns of the range scan are dropped and the depth-feature columns start at zero.
- teacher: a stage A actor labels every visited state with its action (it sees the full stage A
  observation, i.e. the same gas inputs plus the navmesh scan); the actor loss adds
  bc_coef * (1 - updates / (bc_frac * total)) * |tanh(mean) - teacher|^2, decaying to 0.

Auxiliary targets (aux_dims, train_depth.py --aux): privileged quantities stored with each observation (e.g. the
local gas patch around the inlet) are regressed from the actor's last hidden layer by a linear head; aux_coef * the
mean over target groups of their MSE is added to the actor loss. Training only: the policy's inputs do not change.

Scene adversary (scene_classes, train_depth.py --scene_adv, E4): a small classifier predicts the training scene from the
depth features through a gradient-reversal layer; adv_coef * its cross-entropy is added to the critic loss, so the
classifier learns the scene while the encoder is pushed to drop it.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from odorsim.rl.flashsac import Actor, FlashSAC, FlashSACConfig, normalize_all, tanh_log_det


class DepthEncoder(nn.Module):
    def __init__(self, res=64, feat=64):
        super().__init__()
        self.res = res
        self.cnn = nn.Sequential(nn.Conv2d(1, 32, 5, 2), nn.ReLU(), nn.Conv2d(32, 64, 3, 2), nn.ReLU(),
                                 nn.Conv2d(64, 64, 3, 2), nn.ReLU(), nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            n = self.cnn(torch.zeros(1, 1, res, res)).shape[1]
        self.fc, self.ln = nn.Linear(n, feat), nn.LayerNorm(feat)

    def forward(self, img):
        """img (B, H, W): uint8 or float in [0, 255]."""
        x = img.float().unsqueeze(1) / 255.0
        return torch.tanh(self.ln(self.fc(self.cnn(x))))


def random_shift(img, pad=4, gen=None):
    """DrQ augmentation: replicate-pad by `pad` and crop back at a random offset per image. (B, H, W) -> float."""
    B, H, W = img.shape
    x = F.pad(img.float().unsqueeze(1), (pad,) * 4, mode="replicate")[:, 0]
    sy = torch.randint(0, 2 * pad + 1, (B, 1), device=img.device, generator=gen)
    sx = torch.randint(0, 2 * pad + 1, (B, 1), device=img.device, generator=gen)
    rows = (torch.arange(H, device=img.device)[None] + sy)[:, :, None]
    cols = (torch.arange(W, device=img.device)[None] + sx)[:, None, :]
    return x[torch.arange(B, device=img.device)[:, None, None], rows, cols]


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -g


class DepthFlashSAC(FlashSAC):
    def __init__(self, vec_dim, img_shape, priv_dim, act_dim, num_envs, total_updates, device, cfg=FlashSACConfig(),
                 seed=0, feat_dim=64, teacher=False, bc_coef=1.0, bc_frac=0.5, aux_dims=(), aux_coef=0.0,
                 scene_classes=0, adv_coef=0.0):
        self.vec_dim, self.img_shape, self.feat_dim = vec_dim, tuple(img_shape), feat_dim
        self.teacher, self.bc_coef, self.bc_frac, self.total_updates = teacher, bc_coef, bc_frac, total_updates
        self.aux_dims, self.aux_coef = tuple(aux_dims), aux_coef
        self.scene_classes, self.adv_coef = scene_classes, adv_coef
        super().__init__(vec_dim + feat_dim, priv_dim, act_dim, num_envs, total_updates, device, cfg, seed)

    def _build_extra(self):
        self.enc = DepthEncoder(self.img_shape[0], self.feat_dim).to(self.device)
        self.enc_t = copy.deepcopy(self.enc)
        # auxiliary targets (training only, e.g. the local gas patch): a linear head on the actor's last hidden layer,
        # trained with the actor; the targets are stored with each observation in the replay buffer
        self.aux = nn.Linear(self.cfg.actor_hidden, sum(self.aux_dims)).to(self.device) if self.aux_dims else None
        self.adv = (nn.Sequential(nn.Linear(self.feat_dim, 128), nn.ReLU(), nn.Linear(128, self.scene_classes)).to(self.device)
                    if self.scene_classes else None)

    def _actor_params(self):
        return super()._actor_params() + (list(self.aux.parameters()) if self.aux is not None else [])

    def _critic_params(self):
        return (list(self.critic.parameters()) + list(self.enc.parameters())
                + (list(self.adv.parameters()) if self.adv is not None else []))

    def _make_buffer(self, obs_dim, priv_dim, act_dim, num_envs, seed, **_):
        H, W = self.img_shape
        extra_step = {"teacher": ((act_dim,), torch.float32)} if self.teacher else None
        A = sum(self.aux_dims)
        extra_obs = {"img": ((H, W), torch.uint8), **({"aux": ((A,), torch.float16)} if A else {}),
                     **({"scene": ((1,), torch.uint8)} if self.scene_classes else {})}
        return super()._make_buffer(self.vec_dim, priv_dim, act_dim, num_envs, seed,
                                    extra_obs=extra_obs, extra_step=extra_step,
                                    extra_bytes=H * W + (act_dim * 4 if self.teacher else 0) + 2 * A
                                    + (1 if self.scene_classes else 0))

    def split(self, obs):
        H, W = self.img_shape
        img = (obs[:, self.vec_dim:] * 255.0).round().to(torch.uint8).view(-1, H, W)
        return obs[:, :self.vec_dim], img

    @torch.no_grad()
    def features(self, obs):
        vec, img = self.split(obs)
        return torch.cat([vec, self.enc(img)], 1)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        return super().act(self.features(obs), deterministic)

    def store_obs(self, obs, priv, aux=None, scene=None):
        vec, img = self.split(obs)
        self.buffer.add_obs(vec, priv, img=img, **({"aux": aux} if self.aux is not None else {}),
                            **({"scene": scene.view(-1, 1).to(torch.uint8)} if self.adv is not None else {}))

    def bc_weight(self):
        if not self.teacher:
            return 0.0
        return self.bc_coef * max(0.0, 1.0 - self.updates / max(1.0, self.bc_frac * self.total_updates))

    # ---- learning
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
            adv = None
            if self.adv is not None:
                logits = self.adv(GradReverse.apply(f_all)).float()
                tgt = torch.cat([b["scene"], b["next_scene"]]).long().view(-1)
                adv = F.cross_entropy(logits, tgt)
                info.update(adv_loss=adv.item(), adv_acc=(logits.argmax(1) == tgt).float().mean().item())
        x_all = torch.cat([vec_all, f_all.detach().float()], 1)
        if self.updates % c.actor_update_period == 0:
            info.update(self._actor_step(x_all, priv_all, b))
        info.update(self._critic_step(x_all, torch.cat([vec_all, f_all.float()], 1), torch.cat([vec_all, ft_all.float()], 1),
                                      priv_all, b, adv))
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.critic.parameters()), c.tau)
            torch._foreach_lerp_(list(self.enc_t.parameters()), list(self.enc.parameters()), c.tau)
        for s in self.scheds:
            s.step()
        self.updates += 1
        return info

    def _actor_step(self, x_all, priv_all, b):
        c = self.cfg
        B = len(b["obs"])
        w_bc = self.bc_weight()
        with torch.autocast("cuda", dtype=torch.float16, enabled=c.use_amp):
            h_all = self.actor.trunk(x_all, training=True)
            mean_all, std_all = self.actor.heads(h_all)
            mean, std = mean_all[:B], std_all[:B]
            dist = torch.distributions.Normal(mean, std)
            raw = dist.rsample()
            logp = (dist.log_prob(raw) - tanh_log_det(raw)).sum(1)
            a = torch.tanh(raw)
            self.critic.requires_grad_(False)
            qs, _ = self.critic(torch.cat([x_all[:B], priv_all[:B]], 1), a, training=False)
            self.critic.requires_grad_(True)
            q = torch.minimum(qs[0], qs[1])
            temp = self.log_temp.exp().detach()
            loss = (logp * temp - q).mean()
            bc = ((torch.tanh(mean) - b["teacher"]) ** 2).sum(1).mean() if self.teacher else torch.zeros((), device=self.device)
            loss = loss + w_bc * bc
            aux = self.aux_loss(h_all, b)
            loss = loss + self.aux_coef * aux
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
                "bc_loss": bc.item(), "bc_weight": w_bc, **({"aux_loss": aux.item()} if self.aux is not None else {})}

    def aux_loss(self, h_all, b):
        """Mean over the target groups (self.aux_dims) of each group's mean squared error, on obs and next_obs."""
        if self.aux is None:
            return torch.zeros((), device=self.device)
        pred = self.aux(h_all.float())
        tgt = torch.cat([b["aux"], b["next_aux"]]).float()
        err = (pred - tgt) ** 2
        return torch.stack([g.mean() for g in err.split(self.aux_dims, 1)]).mean()

    def _critic_step(self, x_det, x_grad, x_tgt, priv_all, b, adv=None):
        c = self.cfg
        B = len(b["obs"])
        with torch.autocast("cuda", dtype=torch.float16, enabled=c.use_amp):
            with torch.no_grad():
                na, nlogp = self.actor(x_det[B:], training=False)
                ent = self.log_temp.exp() * nlogp
                act_all = torch.cat([b["act"], na])
                tq, tlogp = self.target(torch.cat([x_tgt, priv_all], 1), act_all, training=True)
                nq, nlp = tq.chunk(2, dim=1)[1], tlogp.chunk(2, dim=1)[1]
                sel = nlp.gather(0, nq.argmin(0)[None, :, None].expand(1, -1, nlp.shape[-1]))[0].float()
                target = self._categorical_target(sel, b["rew"], b["done"], ent.float())
            _, plogp = self.critic(torch.cat([x_grad, priv_all], 1), act_all, training=True)
            loss = -(target.unsqueeze(0) * plogp.chunk(2, dim=1)[0]).sum(-1).mean()
            if adv is not None:
                loss = loss + self.adv_coef * adv
        self.opt_c.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.opt_c)
        self.scaler.update()
        normalize_all(self.critic)
        return {"critic_loss": loss.item()}

    # ---- checkpoints
    def state_dict(self):
        sd = super().state_dict()
        sd.update(enc=self.enc.state_dict(), enc_t=self.enc_t.state_dict())
        if self.aux is not None:
            sd["aux"] = self.aux.state_dict()
        if self.adv is not None:
            sd["adv"] = self.adv.state_dict()
        return sd

    def load_state_dict(self, sd):
        super().load_state_dict(sd)
        self.enc.load_state_dict(sd["enc"])
        self.enc_t.load_state_dict(sd["enc_t"])
        if self.aux is not None and "aux" in sd:
            self.aux.load_state_dict(sd["aux"])
        if self.adv is not None and "adv" in sd:
            self.adv.load_state_dict(sd["adv"])

    def policy_state(self):
        return {"algo": "flashsac_depth", "actor": self.actor.state_dict(), "enc": self.enc.state_dict(),
                "vec_dim": self.vec_dim, "img_shape": self.img_shape, "feat_dim": self.feat_dim}


class DepthActorPolicy:
    """Evaluation wrapper: obs (N, vec + H*W) -> action."""

    def __init__(self, p, cfg, act_dim, device, stochastic=False):
        self.vec_dim, self.img_shape = p["vec_dim"], tuple(p["img_shape"])
        self.enc = DepthEncoder(self.img_shape[0], p["feat_dim"]).to(device)
        self.enc.load_state_dict(p["enc"])
        self.actor = Actor(self.vec_dim + p["feat_dim"], cfg["actor_hidden"], act_dim, cfg["actor_blocks"]).to(device)
        self.actor.load_state_dict(p["actor"])
        self.enc.eval()
        self.actor.eval()
        self.stochastic = stochastic

    @torch.no_grad()
    def __call__(self, obs):
        H, W = self.img_shape
        img = (obs[:, self.vec_dim:] * 255.0).round().to(torch.uint8).view(-1, H, W)
        mean, std = self.actor.mean_std(torch.cat([obs[:, :self.vec_dim], self.enc(img)], 1), training=False)
        return torch.tanh(mean + std * torch.randn_like(mean)) if self.stochastic else torch.tanh(mean)


def _remap_cols(new, old, cols_new, cols_old, dim):
    """Copy old[..., cols_old] into new[..., cols_new] along `dim` (other entries of new are kept)."""
    idx_n = torch.tensor(cols_new, device=new.device)
    idx_o = torch.tensor(cols_old, device=old.device)
    new.index_copy_(dim, idx_n, old.index_select(dim, idx_o).to(new.dtype))


@torch.no_grad()
def init_from_stage_a(agent, sd, scan_lo, scan_hi, teacher_dim, actor_only=False, extra=0):
    """Load a stage A FlashSAC agent state (ckpt.pt["agent"]) into a DepthFlashSAC.
    actor_only: sd holds only {"actor": ...} (a stage A policy file); the critic is left as it is.

    Stage A input = obs_A (teacher_dim - extra, includes the scan [scan_lo, scan_hi)) [+ priv + act for the critic].
    New input = vec (obs_A without the scan, + `extra` new entries, zero weights) + depth features (zero weights)
    [+ priv + act].
    """
    V, Fd = agent.vec_dim, agent.feat_dim
    dim_a = teacher_dim - extra
    keep = [i for i in range(dim_a) if not scan_lo <= i < scan_hi]
    assert len(keep) + extra == V

    def first_layer(module, old, n_tail, ensemble):
        cols_old = keep + [dim_a + j for j in range(n_tail)]
        cols_new = list(range(len(keep))) + [V + Fd + j for j in range(n_tail)]
        cur = module.state_dict()
        for k, v in old.items():
            if k.startswith("norm0.") or k.startswith("w0."):
                t = cur[k].clone()
                if k.endswith("w.weight") or (ensemble and k == "w0.weight"):
                    t.zero_()
                    _remap_cols(t, v, cols_new, cols_old, t.dim() - 1)
                elif k.startswith("norm0."):
                    _remap_cols(t, v, cols_new, cols_old, t.dim() - 1)
                cur[k] = t
            else:
                cur[k] = v
        module.load_state_dict(cur)
        normalize_all(module)

    first_layer(agent.actor, sd["actor"], 0, ensemble=False)
    if actor_only:
        return
    tail = agent.critic.norm0.weight.shape[-1] - V - Fd
    first_layer(agent.critic, sd["critic"], tail, ensemble=True)
    first_layer(agent.target, sd["target"], tail, ensemble=True)
    agent.log_temp.copy_(sd["log_temp"])
    agent.G_r_max, agent.G_mean, agent.G_var, agent.G_count = [x.to(agent.device) for x in sd["G"]]
