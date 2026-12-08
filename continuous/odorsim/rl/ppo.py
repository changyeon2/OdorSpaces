"""PPO with a Gaussian policy for the batched env (rsl_rl-style defaults).

Same observations as FlashSAC: the actor sees the env observation, the critic
also sees the privileged features. Timeouts are terminal (time is observed).
"""
from dataclasses import dataclass

import torch
import torch.nn as nn


class RunningNorm(nn.Module):
    def __init__(self, dim, eps=1e-8, clip=10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.eps, self.clip = eps, clip

    @torch.no_grad()
    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean += delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + self.eps)).clamp(-self.clip, self.clip)


def mlp(i, hidden, o):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, priv_dim, act_dim, hidden=(512, 256, 128), init_std=0.5):
        super().__init__()
        self.obs_norm = RunningNorm(obs_dim)
        self.priv_norm = RunningNorm(priv_dim)
        self.actor = mlp(obs_dim, hidden, act_dim)
        self.critic = mlp(obs_dim + priv_dim, hidden, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(torch.log(torch.tensor(init_std)))))

    def dist(self, obs):
        mean = self.actor(self.obs_norm(obs))
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))

    def value(self, obs, priv):
        return self.critic(torch.cat([self.obs_norm(obs), self.priv_norm(priv)], 1))[:, 0]


@dataclass
class PPOConfig:
    num_steps: int = 32
    epochs: int = 5
    minibatches: int = 4
    lr: float = 3e-4
    desired_kl: float = 0.01
    clip: float = 0.2
    value_coef: float = 1.0
    entropy_coef: float = 0.005
    gamma: float = 0.99
    lam: float = 0.95
    max_grad_norm: float = 1.0


class PPO:
    def __init__(self, obs_dim, priv_dim, act_dim, num_envs, device, cfg=PPOConfig(), seed=0, ac=None):
        self.cfg, self.device, self.N = cfg, device, num_envs
        torch.manual_seed(seed)
        self.ac = (ac if ac is not None else ActorCritic(obs_dim, priv_dim, act_dim)).to(device)
        self.opt = torch.optim.Adam(self.ac.parameters(), lr=cfg.lr)
        self.lr = cfg.lr
        T = cfg.num_steps
        z = lambda *s: torch.zeros((T, num_envs) + s, device=device)
        self.obs, self.priv, self.actions = z(obs_dim), z(priv_dim), z(act_dim)
        self.logp, self.rew, self.done, self.val = z(), z(), z(), z()
        self.k = 0
        self.updates = 0

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        d = self.ac.dist(obs)
        return d.mean if deterministic else d.sample()

    @torch.no_grad()
    def record(self, obs, priv, action, rew, done):
        """Store one transition. Returns True when the rollout is full."""
        k = self.k
        self.obs[k], self.priv[k], self.actions[k] = obs, priv, action
        self.logp[k] = self.ac.dist(obs).log_prob(action).sum(1)
        self.val[k] = self.ac.value(obs, priv)
        self.rew[k], self.done[k] = rew, done.float()
        self.k += 1
        return self.k == self.cfg.num_steps

    def update(self, last_obs, last_priv):
        c = self.cfg
        with torch.no_grad():
            T = c.num_steps
            adv = torch.zeros_like(self.rew)
            next_v = self.ac.value(last_obs, last_priv)
            gae = torch.zeros(self.N, device=self.device)
            for t in reversed(range(T)):
                nv = next_v if t == T - 1 else self.val[t + 1]
                delta = self.rew[t] + c.gamma * nv * (1 - self.done[t]) - self.val[t]
                gae = delta + c.gamma * c.lam * (1 - self.done[t]) * gae
                adv[t] = gae
            ret = adv + self.val
        flat = lambda x: x.reshape(-1, *x.shape[2:])
        O, P, A, LP, ADV, RET, V = map(flat, (self.obs, self.priv, self.actions, self.logp, adv, ret, self.val))
        n = O.shape[0]
        mb = n // c.minibatches
        info = {"kl": 0.0, "policy_loss": 0.0, "value_loss": 0.0}
        cnt = 0
        for _ in range(c.epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(c.minibatches):
                idx = perm[i * mb:(i + 1) * mb]
                d = self.ac.dist(O[idx])
                lp = d.log_prob(A[idx]).sum(1)
                with torch.no_grad():  # adaptive learning rate from the KL to the rollout policy
                    old_mu, old_std = self.mu_std_old(O[idx], idx)
                    kl = (torch.log(d.stddev / old_std) + (old_std ** 2 + (old_mu - d.mean) ** 2) / (2 * d.stddev ** 2) - 0.5).sum(1).mean()
                    if kl > c.desired_kl * 2:
                        self.lr = max(1e-5, self.lr / 1.5)
                    elif 0 < kl < c.desired_kl / 2:
                        self.lr = min(1e-2, self.lr * 1.5)
                    for g in self.opt.param_groups:
                        g["lr"] = self.lr
                a = ADV[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                ratio = torch.exp(lp - LP[idx])
                pl = -torch.min(ratio * a, ratio.clamp(1 - c.clip, 1 + c.clip) * a).mean()
                v = self.ac.value(O[idx], P[idx])
                vc = V[idx] + (v - V[idx]).clamp(-c.clip, c.clip)
                vl = torch.max((v - RET[idx]) ** 2, (vc - RET[idx]) ** 2).mean()
                loss = pl + c.value_coef * vl - c.entropy_coef * d.entropy().sum(1).mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), c.max_grad_norm)
                self.opt.step()
                info["kl"] += kl.item()
                info["policy_loss"] += pl.item()
                info["value_loss"] += vl.item()
                cnt += 1
        # normalisers change once per rollout, after the epochs, so stored log-probs stay consistent
        self.ac.obs_norm.update(O)
        self.ac.priv_norm.update(P)
        self.k = 0
        self.updates += 1
        info = {k: v / cnt for k, v in info.items()}
        info.update(lr=self.lr, std=self.ac.log_std.exp().mean().item())
        return info

    def mu_std_old(self, obs, idx):
        # rollout-time distribution parameters, cached at the start of update()
        if not hasattr(self, "_old") or self._old_id != self.updates:
            with torch.no_grad():
                O = self.obs.reshape(-1, self.obs.shape[-1])
                d = self.ac.dist(O)
                self._old = (d.mean.clone(), d.stddev.clone())
                self._old_id = self.updates
        return self._old[0][idx], self._old[1][idx]

    def state_dict(self):
        return dict(ac=self.ac.state_dict(), opt=self.opt.state_dict(), lr=self.lr, updates=self.updates)

    def load_state_dict(self, sd):
        self.ac.load_state_dict(sd["ac"])
        self.opt.load_state_dict(sd["opt"])
        self.lr, self.updates = sd["lr"], sd["updates"]

    def policy_state(self):
        return {"algo": "ppo", "ac": self.ac.state_dict()}
