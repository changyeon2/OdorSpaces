"""PPO with a depth image (stage B control for FlashSAC scratch).

Observation = [vector (stage A without the range scan) | depth in [0, 1], flattened], as DepthFlashSAC.
Actor and critic each have their own small CNN (flashsac_depth.DepthEncoder), trained end to end by
their PPO losses; the critic also sees the privileged features (asymmetric, as in stage A PPO). The
off-policy-only parts of DepthFlashSAC (replay buffer, reservoir, DrQ shifts with an EMA target
encoder) have no counterpart here. Running normalisation covers the vector part only.
"""
import torch
import torch.nn as nn

from odorsim.rl.flashsac_depth import DepthEncoder
from odorsim.rl.ppo import PPO, PPOConfig, RunningNorm, mlp


class PrefixNorm(RunningNorm):
    """RunningNorm over the first `dim` columns (PPO.update passes the full [vector | image] rows)."""

    def update(self, x):
        super().update(x[:, :self.mean.shape[0]])


class DepthActorCritic(nn.Module):
    def __init__(self, vec_dim, img_shape, priv_dim, act_dim, hidden=(512, 256, 128), init_std=0.5, feat_dim=64):
        super().__init__()
        self.vec_dim, self.img_shape = vec_dim, tuple(img_shape)
        self.obs_norm = PrefixNorm(vec_dim)
        self.priv_norm = RunningNorm(priv_dim)
        self.actor_enc = DepthEncoder(self.img_shape[0], feat_dim)
        self.critic_enc = DepthEncoder(self.img_shape[0], feat_dim)
        self.actor = mlp(vec_dim + feat_dim, hidden, act_dim)
        self.critic = mlp(vec_dim + feat_dim + priv_dim, hidden, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(torch.log(torch.tensor(init_std)))))

    def split(self, obs):
        H, W = self.img_shape
        return self.obs_norm(obs[:, :self.vec_dim]), obs[:, self.vec_dim:].view(-1, H, W) * 255.0

    def dist(self, obs):
        vec, img = self.split(obs)
        mean = self.actor(torch.cat([vec, self.actor_enc(img)], 1))
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))

    def value(self, obs, priv):
        vec, img = self.split(obs)
        return self.critic(torch.cat([vec, self.critic_enc(img), self.priv_norm(priv)], 1))[:, 0]


class DepthPPO(PPO):
    def __init__(self, vec_dim, img_shape, priv_dim, act_dim, num_envs, device, cfg=PPOConfig(), seed=0, feat_dim=64):
        torch.manual_seed(seed)
        ac = DepthActorCritic(vec_dim, img_shape, priv_dim, act_dim, feat_dim=feat_dim)
        self.vec_dim, self.img_shape, self.feat_dim = vec_dim, tuple(img_shape), feat_dim
        super().__init__(vec_dim + img_shape[0] * img_shape[1], priv_dim, act_dim, num_envs, device, cfg, seed, ac=ac)

    def mu_std_old(self, obs, idx, chunk=8192):
        # as PPO.mu_std_old, in chunks: the CNN over the whole rollout at once needs several GB
        if not hasattr(self, "_old") or self._old_id != self.updates:
            with torch.no_grad():
                O = self.obs.reshape(-1, self.obs.shape[-1])
                mu, sd = [], []
                for i in range(0, O.shape[0], chunk):
                    d = self.ac.dist(O[i:i + chunk])
                    mu.append(d.mean)
                    sd.append(d.stddev)
                self._old = (torch.cat(mu), torch.cat(sd))
                self._old_id = self.updates
        return self._old[0][idx], self._old[1][idx]

    def policy_state(self):
        return {"algo": "ppo_depth", "ac": self.ac.state_dict(), "vec_dim": self.vec_dim, "img_shape": self.img_shape,
                "feat_dim": self.feat_dim}
