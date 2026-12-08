"""FlashSAC (Kim, Lee et al., arXiv:2604.04539), ported from the official MIT-licensed
implementation (github.com/Holiday-Robot/FlashSAC, commit 87edc90) for a batched torch env.

Kept from the official code: unit-norm linear layers with weight re-normalisation
after every step, BatchNorm-in-the-loop (CrossQ-style joint forward of s and s'),
2-critic ensemble with a 101-bin categorical value, reward scaling by the running
return scale (G_max = 5), zeta-distributed noise repetition, target entropy from
sigma = 0.15, cosine LR decay, AMP. Added: asymmetric critic (privileged features).
"""
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- layers (official code)
class UnitLinear(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.w = nn.Linear(i, o, bias=False)
        nn.init.orthogonal_(self.w.weight, gain=1)

    def forward(self, x):
        return self.w(x)

    def normalize_parameters(self):
        self.w.weight.copy_(F.normalize(self.w.weight, dim=-1, eps=1e-8))


class UnitBatchNorm(nn.Module):
    def __init__(self, d, momentum=0.01, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))
        self.register_buffer("running_mean", torch.zeros(d))
        self.register_buffer("running_var", torch.ones(d))
        self.momentum, self.eps = momentum, eps

    def forward(self, x, training):
        return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias,
                            training=training, momentum=self.momentum, eps=self.eps)

    def normalize_parameters(self):
        s, b = self.weight.data, self.bias.data
        f = math.sqrt(s.shape[-1]) * torch.rsqrt(torch.sum(s * s + b * b, -1, keepdim=True) + 1e-8)
        s.mul_(f)
        b.mul_(f)


class UnitRMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, self.weight.shape, self.weight, eps=self.eps)

    def normalize_parameters(self):
        s = self.weight.data
        s.mul_(math.sqrt(s.shape[-1]) * torch.rsqrt(torch.sum(s * s, -1, keepdim=True) + 1e-8))


class Block(nn.Module):
    def __init__(self, d, expansion=4):
        super().__init__()
        self.w1, self.w2 = UnitLinear(d, d * expansion), UnitLinear(d * expansion, d)
        self.n1, self.n2 = UnitBatchNorm(d * expansion), UnitBatchNorm(d)

    def forward(self, x, training):
        y = F.relu(self.n1(self.w1(x), training))
        y = F.relu(self.n2(self.w2(y), training))
        return x + y


class EnsembleUnitLinear(nn.Module):
    def __init__(self, n, i, o):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n, o, i))
        for k in range(n):
            nn.init.orthogonal_(self.weight.data[k], gain=1)

    def forward(self, x):
        return torch.einsum("nbi,noi->nbo", x, self.weight)

    def normalize_parameters(self):
        self.weight.copy_(F.normalize(self.weight, dim=-1, eps=1e-8))


class EnsembleUnitBatchNorm(nn.Module):
    def __init__(self, n, d, momentum=0.01, eps=1e-5):
        super().__init__()
        self.momentum, self.eps = momentum, eps
        self.weight = nn.Parameter(torch.ones(n, d))
        self.bias = nn.Parameter(torch.zeros(n, d))
        self.register_buffer("running_mean", torch.zeros(n, d))
        self.register_buffer("running_var", torch.ones(n, d))

    def forward(self, x, training):
        if training:
            mean = x.mean(1, keepdim=True)
            var = x.var(1, correction=0, keepdim=True)
            with torch.no_grad():
                B = x.shape[1]
                self.running_mean.lerp_(mean.squeeze(1).float(), self.momentum)
                self.running_var.lerp_((var.squeeze(1) * (B / (B - 1))).float(), self.momentum)
            x = (x - mean) * torch.rsqrt(var + self.eps)
        else:
            x = (x - self.running_mean.unsqueeze(1)) * torch.rsqrt(self.running_var.unsqueeze(1) + self.eps)
        return x * self.weight.unsqueeze(1) + self.bias.unsqueeze(1)

    def normalize_parameters(self):
        s, b = self.weight.data, self.bias.data
        f = math.sqrt(s.shape[-1]) * torch.rsqrt(torch.sum(s * s + b * b, -1, keepdim=True) + 1e-8)
        s.mul_(f)
        b.mul_(f)


class EnsembleUnitRMSNorm(nn.Module):
    def __init__(self, n, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n, d))
        self.eps = eps

    def forward(self, x):
        return x / torch.sqrt(torch.mean(x * x, -1, keepdim=True) + self.eps) * self.weight.unsqueeze(1)

    def normalize_parameters(self):
        s = self.weight.data
        s.mul_(math.sqrt(s.shape[-1]) * torch.rsqrt(torch.sum(s * s, -1, keepdim=True) + 1e-8))


class EnsembleBlock(nn.Module):
    def __init__(self, n, d, expansion=4):
        super().__init__()
        self.w1, self.w2 = EnsembleUnitLinear(n, d, d * expansion), EnsembleUnitLinear(n, d * expansion, d)
        self.n1, self.n2 = EnsembleUnitBatchNorm(n, d * expansion), EnsembleUnitBatchNorm(n, d)

    def forward(self, x, training):
        y = F.relu(self.n1(self.w1(x), training))
        y = F.relu(self.n2(self.w2(y), training))
        return x + y


def tanh_log_det(x):
    return 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x))


class Actor(nn.Module):
    def __init__(self, obs_dim, hidden, act_dim, blocks, log_std_min=-10.0, log_std_max=2.0):
        super().__init__()
        self.norm0, self.w0 = UnitBatchNorm(obs_dim), UnitLinear(obs_dim, hidden)
        self.blocks = nn.ModuleList([Block(hidden) for _ in range(blocks)])
        self.post = UnitRMSNorm(hidden)
        self.mean_w, self.std_w = UnitLinear(hidden, act_dim), UnitLinear(hidden, act_dim)
        self.mean_b = nn.Parameter(torch.zeros(act_dim))
        self.std_b = nn.Parameter(torch.zeros(act_dim))
        self.lmin, self.lmax = log_std_min, log_std_max

    def trunk(self, obs, training):
        """The last hidden layer (before the mean / std heads)."""
        x = self.w0(self.norm0(obs, training))
        for b in self.blocks:
            x = b(x, training)
        return self.post(x)

    def mean_std(self, obs, training):
        return self.heads(self.trunk(obs, training))

    def heads(self, x):
        mean = F.linear(x, self.mean_w.w.weight, self.mean_b)
        raw = F.linear(x, self.std_w.w.weight, self.std_b)
        log_std = self.lmin + (self.lmax - self.lmin) * 0.5 * (1 + torch.tanh(raw))
        return mean, torch.exp(log_std)

    def forward(self, obs, training):
        mean, std = self.mean_std(obs, training)
        dist = torch.distributions.Normal(mean, std)
        raw = dist.rsample()
        logp = (dist.log_prob(raw) - tanh_log_det(raw)).sum(1)
        return torch.tanh(raw), logp


class Critic(nn.Module):
    def __init__(self, in_dim, hidden, blocks, bins, vmin, vmax, n=2):
        super().__init__()
        self.n = n
        self.norm0, self.w0 = EnsembleUnitBatchNorm(n, in_dim), EnsembleUnitLinear(n, in_dim, hidden)
        self.blocks = nn.ModuleList([EnsembleBlock(n, hidden) for _ in range(blocks)])
        self.post = EnsembleUnitRMSNorm(n, hidden)
        self.out_w = EnsembleUnitLinear(n, hidden, bins)
        self.out_b = nn.Parameter(torch.zeros(n, bins))
        self.register_buffer("bin_values", torch.linspace(vmin, vmax, bins).reshape(1, 1, -1))

    def forward(self, obs, act, training):
        x = torch.cat([obs, act], -1).unsqueeze(0).expand(self.n, -1, -1)
        x = self.w0(self.norm0(x, training))
        for b in self.blocks:
            x = b(x, training)
        x = self.post(x)
        logp = F.log_softmax(self.out_w(x) + self.out_b.unsqueeze(1), -1)
        return torch.sum(torch.exp(logp) * self.bin_values, -1), logp


def normalize_all(module):
    with torch.no_grad():
        for m in module.modules():
            if m is not module and hasattr(m, "normalize_parameters"):
                m.normalize_parameters()


# ----------------------------------------------------------------------------- agent
@dataclass
class FlashSACConfig:
    actor_hidden: int = 128
    actor_blocks: int = 2
    critic_hidden: int = 256
    critic_blocks: int = 2
    bins: int = 101
    G_max: float = 5.0
    lr_peak: float = 3e-4
    lr_end: float = 1.5e-4
    batch_size: int = 2048
    updates_per_step: int = 2
    actor_update_period: int = 2
    tau: float = 0.01
    temp_init: float = 0.01
    temp_target_sigma: float = 0.15
    zeta_mu: float = 2.0
    zeta_max: int = 16
    gamma: float = 0.99
    n_step: int = 3
    buffer_bytes: float = 4e9
    reservoir_frac: float = 0.0  # share of buffer memory kept as a uniform sample of evicted 16-step blocks
    reservoir_batch_frac: float = 0.2  # share of each batch drawn from the reservoir
    min_buffer: int = 100_000
    use_amp: bool = True
    declare_bias: float = 0.0  # initial bias of the last action dim's mean (pre-tanh); < 0 makes declaring rare at first
    declare_fresh_noise: bool = False  # the last action dim draws new exploration noise every step (not held)


def _nstep(rew, done, n_step, gamma, idx):
    """n-step return and termination along the time index; idx(k) gives the (time, env) index of step k."""
    ret = torch.zeros(len(idx(0)[1]), device=rew.device)
    alive = torch.ones_like(ret)
    for k in range(n_step):
        lk, env = idx(k)
        ret += alive * (gamma ** k) * rew[lk, env]
        alive = alive * (1 - done[lk, env])
    return ret, alive


class ReplayBuffer:
    """Circular [L, N] storage; next obs is the next time index (timeouts are terminal: time is observed).

    With `reservoir_blocks` > 0, every 16-step block about to be overwritten is offered
    to a reservoir (Algorithm R), so the reservoir is a uniform sample of all evicted data
    (e.g. sources no longer in the gas pool).
    `extra_obs` / `extra_step`: {name: (shape, dtype)} fields stored per observation (sampled
    with a next_ copy, e.g. a uint8 depth image) or per step (e.g. a teacher action).
    """
    BLOCK = 16

    def __init__(self, L, N, obs_dim, priv_dim, act_dim, device, reservoir_blocks=0, seed=0, extra_obs=None, extra_step=None):
        self.L, self.N = L, N
        f16, f32 = torch.float16, torch.float32
        self.obs_spec = {"obs": ((obs_dim,), f16), "priv": ((priv_dim,), f16), **(extra_obs or {})}
        self.step_spec = {"act": ((act_dim,), f32), "rew": ((), f32), "done": ((), f32), **(extra_step or {})}
        spec = {**self.obs_spec, **self.step_spec}
        self.data = {k: torch.zeros((L, N) + tuple(sh), dtype=dt, device=device) for k, (sh, dt) in spec.items()}
        self.t = 0  # number of time indices written
        self.R = reservoir_blocks
        if self.R:
            K = self.R * self.BLOCK
            self.res = {k: torch.zeros((K, N) + tuple(sh), dtype=dt, device=device) for k, (sh, dt) in spec.items()}
            self.r_filled, self.r_seen = 0, 0
            self.r_rng = np.random.default_rng(seed)

    def __getattr__(self, k):  # buffer.obs, buffer.rew, ... as before
        data = self.__dict__.get("data", {})
        if k in data:
            return data[k]
        raise AttributeError(k)

    def _offer_block(self):
        """Rows t .. t+15 (mod L) hold the oldest block; offer it to the reservoir before it is overwritten."""
        self.r_seen += 1
        if self.r_filled < self.R:
            j = self.r_filled
            self.r_filled += 1
        else:
            j = int(self.r_rng.integers(self.r_seen))
            if j >= self.R:
                return
        rows = (self.t + torch.arange(self.BLOCK, device=self.obs.device)) % self.L
        dst = slice(j * self.BLOCK, (j + 1) * self.BLOCK)
        for k, v in self.data.items():
            self.res[k][dst] = v[rows]

    def add_obs(self, obs, priv, **extra):
        if self.R and self.t >= self.L and self.t % self.BLOCK == 0:
            self._offer_block()
        i = self.t % self.L
        self.data["obs"][i] = obs
        self.data["priv"][i] = priv
        for k, v in extra.items():
            self.data[k][i] = v

    def add_step(self, act, rew, done, **extra):
        i = self.t % self.L
        self.data["act"][i], self.data["rew"][i], self.data["done"][i] = act, rew, done.float()
        for k, v in extra.items():
            self.data[k][i] = v
        self.t += 1

    def size(self):
        return min(self.t, self.L - 1) * self.N

    def _gather(self, store, rew, done, t0, env, n_step, gamma, wrap):
        ret, alive = _nstep(rew, done, n_step, gamma, lambda k: (wrap(t0 + k), env))
        l0, ln = wrap(t0), wrap(t0 + n_step)
        out = {k: store[k][l0, env] for k in self.step_spec if k not in ("rew", "done")}
        out.update(rew=ret, done=1 - alive)
        for k in self.obs_spec:
            out[k], out["next_" + k] = store[k][l0, env], store[k][ln, env]
        return out

    def sample(self, B, n_step, gamma, gen, reservoir_frac=0.0):
        d = self.obs.device
        Br = int(B * reservoir_frac) if self.R and self.r_filled > 0 else 0
        span = min(self.t, self.L - 1) - n_step
        tau = self.t - min(self.t, self.L - 1) + torch.randint(0, span, (B - Br,), device=d, generator=gen)
        env = torch.randint(0, self.N, (B - Br,), device=d, generator=gen)
        out = self._gather(self.data, self.rew, self.done, tau, env, n_step, gamma, lambda x: x % self.L)
        if Br:
            blk = torch.randint(0, self.r_filled, (Br,), device=d, generator=gen)
            r0 = blk * self.BLOCK + torch.randint(0, self.BLOCK - n_step, (Br,), device=d, generator=gen)
            renv = torch.randint(0, self.N, (Br,), device=d, generator=gen)
            res = self._gather(self.res, self.res["rew"], self.res["done"], r0, renv, n_step, gamma, lambda x: x)
            out = {k: torch.cat([out[k], res[k]]) for k in out}
        for k in ("obs", "priv", "next_obs", "next_priv"):
            out[k] = out[k].float()
        return out


class FlashSAC:
    def __init__(self, obs_dim, priv_dim, act_dim, num_envs, total_updates, device, cfg=FlashSACConfig(), seed=0):
        self.cfg, self.device = cfg, device
        self.act_dim = act_dim
        self.gen = torch.Generator(device=device).manual_seed(seed + 17)
        c = cfg
        self.actor = Actor(obs_dim, c.actor_hidden, act_dim, c.actor_blocks).to(device)
        cin = self._critic_obs_dim(obs_dim) + priv_dim + act_dim
        self.critic = Critic(cin, c.critic_hidden, c.critic_blocks, c.bins, -c.G_max, c.G_max).to(device)
        self.target = Critic(cin, c.critic_hidden, c.critic_blocks, c.bins, -c.G_max, c.G_max).to(device)
        self.target.load_state_dict(self.critic.state_dict())
        self.log_temp = torch.tensor([math.log(c.temp_init)], device=device, requires_grad=True)
        for m in (self.actor, self.critic, self.target):
            normalize_all(m)
        with torch.no_grad():
            self.actor.mean_b[-1] = c.declare_bias
        self._build_extra()
        self.opt_a = torch.optim.Adam(self._actor_params(), lr=c.lr_peak)
        self.opt_c = torch.optim.Adam(self._critic_params(), lr=c.lr_peak)
        self.opt_t = torch.optim.Adam([self.log_temp], lr=c.lr_peak)
        sched = lambda s: (c.lr_end + (c.lr_peak - c.lr_end) * 0.5 * (1 + math.cos(math.pi * min(s / max(total_updates, 1), 1.0)))) / c.lr_peak
        self.scheds = [torch.optim.lr_scheduler.LambdaLR(o, sched) for o in (self.opt_a, self.opt_c, self.opt_t)]
        self.scaler = torch.amp.GradScaler("cuda", enabled=c.use_amp)
        self.target_entropy = 0.5 * act_dim * math.log(2 * math.pi * math.e * c.temp_target_sigma ** 2)
        self.buffer = self._make_buffer(obs_dim, priv_dim, act_dim, num_envs, seed)
        ns = torch.arange(1, c.zeta_max + 1, dtype=torch.float32)
        pmf = ns ** (-c.zeta_mu)
        self.zeta_cdf = torch.cumsum(pmf / pmf.sum(), 0).to(device)
        self.noise = torch.randn((num_envs, act_dim), device=device, generator=self.gen)
        self.noise_n, self.noise_count = 1, 0
        # reward scaling state (per env discounted return)
        self.G_r = torch.zeros(num_envs, device=device)
        self.G_r_max = torch.zeros((), device=device)
        self.G_mean, self.G_var, self.G_count = torch.zeros((), device=device), torch.ones((), device=device), torch.tensor(1e-4, device=device)
        self.updates = 0

    # ---- construction hooks (odorsim/rl/flashsac_depth.py adds a depth encoder; teacher_student.py a privileged encoder)
    def _build_extra(self):
        pass

    def _critic_obs_dim(self, obs_dim):
        """Observation part of the critic input (the actor's input by default)."""
        return obs_dim

    def _actor_params(self):
        return list(self.actor.parameters())

    def _critic_params(self):
        return list(self.critic.parameters())

    def _make_buffer(self, obs_dim, priv_dim, act_dim, num_envs, seed, extra_obs=None, extra_step=None, extra_bytes=0):
        c = self.cfg
        bytes_per = (obs_dim + priv_dim) * 2 + act_dim * 4 + 8 + extra_bytes
        rows = int(c.buffer_bytes // (bytes_per * num_envs))
        R = int(rows * c.reservoir_frac) // ReplayBuffer.BLOCK
        return ReplayBuffer(rows - R * ReplayBuffer.BLOCK, num_envs, obs_dim, priv_dim, act_dim, self.device,
                            reservoir_blocks=R, seed=seed, extra_obs=extra_obs, extra_step=extra_step)

    # ---- acting
    @torch.no_grad()
    def act(self, obs, deterministic=False):
        mean, std = self.actor.mean_std(obs, training=False)
        if deterministic:
            return torch.tanh(mean)
        if self.noise_count == 0 or self.noise_count >= self.noise_n:
            self.noise = torch.randn_like(mean)
            u = torch.rand((), device=self.device, generator=self.gen)
            self.noise_n = int(torch.argmax((u < self.zeta_cdf).int()).item()) + 1
            self.noise_count = 0
        self.noise_count += 1
        noise = self.noise
        if self.cfg.declare_fresh_noise:
            noise = torch.cat([noise[:, :-1], torch.randn_like(noise[:, -1:])], 1)
        return torch.tanh(mean + std * noise)

    @torch.no_grad()
    def observe_reward(self, rew, done):
        self.G_r = self.cfg.gamma * (1 - done.float()) * self.G_r + rew
        self.G_r_max = torch.maximum(self.G_r_max, self.G_r.abs().max())
        x = self.G_r
        bm, bv, bc = x.mean(), x.var(unbiased=False), float(x.numel())
        delta = bm - self.G_mean
        tot = self.G_count + bc
        self.G_mean = self.G_mean + delta * bc / tot
        self.G_var = (self.G_var * self.G_count + bv * bc + delta ** 2 * self.G_count * bc / tot) / tot
        self.G_count = tot

    def scale_reward(self, r):
        return r / torch.maximum(torch.sqrt(self.G_var + 1e-8), self.G_r_max / self.cfg.G_max)

    # ---- learning
    def update(self):
        c = self.cfg
        b = self.buffer.sample(c.batch_size, c.n_step, c.gamma, self.gen, c.reservoir_batch_frac)
        b["rew"] = self.scale_reward(b["rew"])
        info = {}
        if self.updates % c.actor_update_period == 0:
            info.update(self._update_actor(b))
        info.update(self._update_critic(b))
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.critic.parameters()), c.tau)
        for s in self.scheds:
            s.step()
        self.updates += 1
        return info

    def _update_actor(self, b):
        c = self.cfg
        with torch.autocast("cuda", dtype=torch.float16, enabled=c.use_amp):
            a_all, logp_all = self.actor(torch.cat([b["obs"], b["next_obs"]]), training=True)
            a, logp = a_all.chunk(2)[0], logp_all.chunk(2)[0]
            self.critic.requires_grad_(False)
            qs, _ = self.critic(torch.cat([b["obs"], b["priv"]], 1), a, training=False)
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

    def _update_critic(self, b):
        c = self.cfg
        with torch.autocast("cuda", dtype=torch.float16, enabled=c.use_amp):
            with torch.no_grad():
                na, nlogp = self.actor(b["next_obs"], training=False)
                ent = self.log_temp.exp() * nlogp
                obs_all = torch.cat([torch.cat([b["obs"], b["priv"]], 1), torch.cat([b["next_obs"], b["next_priv"]], 1)])
                act_all = torch.cat([b["act"], na])
                tq, tlogp = self.target(obs_all, act_all, training=True)
                nq, nlp = tq.chunk(2, dim=1)[1], tlogp.chunk(2, dim=1)[1]
                sel = nlp.gather(0, nq.argmin(0)[None, :, None].expand(1, -1, nlp.shape[-1]))[0].float()
                target = self._categorical_target(sel, b["rew"], b["done"], ent.float())
            _, plogp = self.critic(obs_all, act_all, training=True)
            loss = -(target.unsqueeze(0) * plogp.chunk(2, dim=1)[0]).sum(-1).mean()
        self.opt_c.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.opt_c)
        self.scaler.update()
        normalize_all(self.critic)
        return {"critic_loss": loss.item()}

    def _categorical_target(self, logp, rew, done, ent):
        c = self.cfg
        vmin, vmax = -c.G_max, c.G_max
        width = (vmax - vmin) / (c.bins - 1)
        bins = torch.linspace(vmin, vmax, c.bins, device=self.device).view(1, -1)
        tv = (rew[:, None] + (c.gamma ** c.n_step) * (bins - ent[:, None]) * (1 - done[:, None])).clamp(vmin, vmax)
        pos = (tv - vmin) / width
        lo = pos.floor().long().clamp(0, c.bins - 1)
        up = (lo + 1).clamp(0, c.bins - 1)
        frac = pos - lo.float()
        p = logp.exp()
        out = torch.zeros_like(p)
        out.scatter_add_(1, lo, p * (1 - frac))
        out.scatter_add_(1, up, p * frac)
        return out

    def state_dict(self):
        return dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(), target=self.target.state_dict(),
                    log_temp=self.log_temp.detach().clone(), opt_a=self.opt_a.state_dict(), opt_c=self.opt_c.state_dict(),
                    opt_t=self.opt_t.state_dict(), scheds=[s.state_dict() for s in self.scheds], scaler=self.scaler.state_dict(),
                    G=(self.G_r_max, self.G_mean, self.G_var, self.G_count), updates=self.updates)

    def load_state_dict(self, sd):
        self.actor.load_state_dict(sd["actor"])
        self.critic.load_state_dict(sd["critic"])
        self.target.load_state_dict(sd["target"])
        with torch.no_grad():
            self.log_temp.copy_(sd["log_temp"])
        self.opt_a.load_state_dict(sd["opt_a"])
        self.opt_c.load_state_dict(sd["opt_c"])
        self.opt_t.load_state_dict(sd["opt_t"])
        for s, d in zip(self.scheds, sd["scheds"]):
            s.load_state_dict(d)
        self.scaler.load_state_dict(sd["scaler"])
        self.G_r_max, self.G_mean, self.G_var, self.G_count = sd["G"]
        self.updates = sd["updates"]

    def policy_state(self):
        return {"algo": "flashsac", "actor": self.actor.state_dict()}
