"""Stage A training: FlashSAC or PPO on the batched continuous gas-navigation env.

    python train.py --algo flashsac --sensor single_active --seed 0 --run_dir runs/x

Resumes from <run_dir>/ckpt.pt if it exists (the replay buffer is not saved).
Policy snapshots snap_1.pt ... snap_<n>.pt are written at k/n of --env_steps (n = --snapshots, 8 as the
paper's checkpoints for val selection); snap_<n>.pt is the final policy, also written as policy.pt.
"""
import argparse
import json
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from odorsim.rl.flashsac import FlashSAC, FlashSACConfig
from odorsim.rl.ppo import PPO, PPOConfig
from odorsim.tasks import DEFAULT, TASKS, env_kwargs
from odorsim.vec_env import SPLITS, EnvConfig, VecOdorEnv, heldout_source


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["flashsac", "ppo"], required=True)
    ap.add_argument("--sensor", default="single_active")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default=DEFAULT, choices=sorted(TASKS), help="odorsim/tasks.py")
    ap.add_argument("--env_steps", type=float, default=50e6)
    ap.add_argument("--num_envs", type=int, default=1024)
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--refresh_every", type=float, default=1e6, help="env steps between pool refreshes")
    ap.add_argument("--refresh_k", type=int, default=4)
    ap.add_argument("--curriculum_frac", type=float, default=0.5)
    ap.add_argument("--start_mode", default="threshold", choices=["threshold", "random"])
    ap.add_argument("--spawn_mode", default="linear", choices=["linear", "uniform", "cell", "level"],
                    help="linear: global 3->9 m ramp; uniform: 1-9 m from the start; cell/level: odorsim/curriculum.py")
    ap.add_argument("--pool_policy", default="random", choices=["random", "scheduled"],
                    help="scheduled: evict the oldest slots, refill half least-recently-loaded, half by learnability, "
                         "keep >= --min_per_scene slots per scene")
    ap.add_argument("--min_per_scene", type=int, default=2)
    ap.add_argument("--time_stride", type=int, default=1)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--gain", type=float, nargs=2, default=(1.0, 1.0))
    ap.add_argument("--algo_kw", nargs="*", default=[], help="algorithm config overrides, e.g. entropy_coef=0.02")
    ap.add_argument("--declare_ends", action=argparse.BooleanOptionalAction, default=True,
                    help="a false declaration ends the episode (the paper's stop rule)")
    ap.add_argument("--snapshots", type=int, default=8)
    ap.add_argument("--no_declare_frac", type=float, default=0.0,
                    help="exploration only: this share of the envs never executes a declare (the stored action is the "
                         "executed one; env rules unchanged); their episodes are left out of the training log")
    ap.add_argument("--no_declare_until", type=float, default=0.5, help="share of training with --no_declare_frac on")
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--log_every", type=float, default=60.0)
    ap.add_argument("--ckpt_every", type=float, default=600.0)
    return ap.parse_args()


class PoolScheduler:
    """Chooses which (scene, source) recordings live in the GPU gas pool.

    random: the original Stage A behaviour (replace random slots by sources drawn uniformly
    over scenes, then sources). scheduled: replace the slots resident longest; half of the
    newcomers are the least recently loaded sources (never-loaded first), half are drawn by
    learnability sum_b p(1-p) when a cell curriculum is active; a slot whose scene would drop
    below `min_per_scene` resident slots is refilled from the same scene.
    """

    def __init__(self, env, a, rng):
        self.env, self.a, self.rng = env, a, rng
        self.keys = list(env.src_index)
        hf = getattr(a, "holdout_sources", 0.0)
        if hf > 0:  # diagnostic: never load the held-out sources of the train scenes
            assert a.pool_policy == "scheduled", "--holdout_sources needs --pool_policy scheduled"
            self.keys = [k for k in self.keys if not heldout_source(k[0], env.assets[k[0]].cand_ids[k[1]], hf)]
        self.last = {k: -1.0 for k in self.keys}
        self.loaded_at = [0.0] * a.slots
        self.resident = [None] * a.slots

    def _random_key(self):
        s = SPLITS["train"][self.rng.integers(len(SPLITS["train"]))]
        return (s, int(self.rng.integers(len(self.env.assets[s].cand_ids))))

    def initial(self, step):
        if self.a.pool_policy == "random":
            keys = [self._random_key() for _ in range(self.a.slots)]
        else:
            keys = []
            for s in SPLITS["train"]:
                own = [k for k in self.keys if k[0] == s]
                keys += [own[i] for i in self.rng.choice(len(own), min(len(own), self.a.min_per_scene), replace=False)]
            rest = [k for k in self.keys if k not in keys]
            keys += [rest[i] for i in self.rng.choice(len(rest), self.a.slots - len(keys), replace=False)]
        self.installed(list(range(self.a.slots)), keys, step)
        return keys

    def installed(self, slots, keys, step):
        for p, k in zip(slots, keys):
            self.resident[p], self.loaded_at[p] = k, step
            self.last[k] = step

    def next_swap(self, step):
        k = self.a.refresh_k
        if self.a.pool_policy == "random":
            return self.rng.choice(self.a.slots, k, replace=False).tolist(), [self._random_key() for _ in range(k)]
        slots = sorted(range(self.a.slots), key=lambda p: self.loaded_at[p])[:k]
        leaving = {self.resident[p] for p in slots}
        staying = [self.resident[p] for p in range(self.a.slots) if p not in slots]
        taken = set(staying)
        cur = self.env.curriculum
        learn = None
        if cur is not None and hasattr(cur, "p"):
            p = cur.p
            learn = (p * (1 - p)).sum(1).cpu().numpy()
        out = []
        for i, slot in enumerate(slots):
            scene = self.resident[slot][0]
            count = sum(1 for kk in staying if kk[0] == scene)
            pool = [kk for kk in self.keys if kk not in taken and kk not in leaving]
            if count < self.a.min_per_scene:
                pool = [kk for kk in pool if kk[0] == scene] or pool
            if learn is not None and i % 2 == 1:
                w = np.array([learn[self.env.src_index[kk]] for kk in pool]) + 1e-6
                key = pool[self.rng.choice(len(pool), p=w / w.sum())]
            else:
                oldest = min(self.last[kk] for kk in pool)
                cands = [kk for kk in pool if self.last[kk] == oldest]
                key = cands[self.rng.integers(len(cands))]
            out.append(key)
            taken.add(key)
            staying.append(key)
        return slots, out

    def stats(self, env):
        res = [k for k in self.resident if k is not None]
        row = dict(pool_scenes=len({k[0] for k in res}), pool_distinct=len(set(res)),
                   sources_seen=sum(1 for v in self.last.values() if v >= 0))
        cur = env.curriculum
        if cur is not None and hasattr(cur, "p"):
            row.update(cur.stats(env.slot_sid, env.slot_bin_ok))
        elif cur is not None:
            row.update(cur.stats())
        return row


def main():
    a = parse()
    os.makedirs(a.run_dir, exist_ok=True)
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    cfg = EnvConfig(**env_kwargs(a.task), sensor=a.sensor, num_envs=a.num_envs, num_slots=a.slots,
                    start_mode=a.start_mode, spawn_mode=a.spawn_mode, time_stride=a.time_stride, mirror=a.mirror,
                    gain_range=tuple(a.gain), declare_ends=a.declare_ends)
    env = VecOdorEnv(cfg, SPLITS["train"], dev, seed=a.seed)
    pool = PoolScheduler(env, a, rng)

    N = a.num_envs
    kw = {}
    for s in a.algo_kw:
        k, v = s.split("=", 1)
        kw[k] = type(getattr(FlashSACConfig if a.algo == "flashsac" else PPOConfig, k))(v)
    if a.algo == "flashsac":
        fcfg = FlashSACConfig(**kw)
        total_updates = int(a.env_steps / N * fcfg.updates_per_step)
        agent = FlashSAC(env.obs_dim, env.priv_dim, env.act_dim, N, total_updates, dev, fcfg, seed=a.seed)
        algo_cfg = asdict(fcfg)
    else:
        pcfg = PPOConfig(**kw)
        agent = PPO(env.obs_dim, env.priv_dim, env.act_dim, N, dev, pcfg, seed=a.seed)
        algo_cfg = asdict(pcfg)

    env_steps = 0
    ckpt_path = os.path.join(a.run_dir, "ckpt.pt")
    if os.path.exists(ckpt_path):
        sd = torch.load(ckpt_path, map_location=dev, weights_only=False)
        agent.load_state_dict(sd["agent"])
        env_steps = sd["env_steps"]
        rng = np.random.default_rng(a.seed + env_steps)
        print(f"resumed from {ckpt_path} at {env_steps:.3g} env steps", flush=True)
    json.dump(dict(args=vars(a), env=asdict(cfg), algo=algo_cfg, obs_dim=env.obs_dim, act_dim=env.act_dim),
              open(os.path.join(a.run_dir, "config.json"), "w"), indent=1)

    t_load = time.time()
    env.load_slots(pool.initial(env_steps))
    print(f"loaded {a.slots} slots in {time.time() - t_load:.0f}s; obs {env.obs_dim} act {env.act_dim}", flush=True)
    swap_slots, keys = pool.next_swap(env_steps)
    pending = env.prefetch(keys)
    next_refresh = env_steps + a.refresh_every

    def set_curriculum():
        if a.spawn_mode != "linear":
            env.spawn_range = (cfg.spawn_min, cfg.spawn_max)
            return
        frac = env_steps / a.env_steps
        env.spawn_range = (cfg.spawn_min, min(cfg.spawn_max, 3.0 + (cfg.spawn_max - 3.0) * frac / a.curriculum_frac))

    set_curriculum()
    env.reset()
    obs, priv = env._observe(), env.privileged()
    if a.algo == "flashsac":
        agent.buffer.add_obs(obs, priv)

    log_f = open(os.path.join(a.run_dir, "log.jsonl"), "a")
    episodes = {k: [] for k in ("success", "spl", "final_geo", "geo0", "length", "collisions", "declares")}
    last_log = last_ckpt = time.time()
    steps_at_log = env_steps
    upd_info = {}

    def save(path):
        torch.save(dict(agent=agent.state_dict(), env_steps=env_steps), path + ".tmp")
        os.replace(path + ".tmp", path)

    def save_policy(path):
        torch.save(dict(policy=agent.policy_state(), sensor=a.sensor, obs_dim=env.obs_dim, act_dim=env.act_dim,
                        priv_dim=env.priv_dim, env_steps=env_steps, pool_keys=list(env.slot_key)), path)

    snap_k = int(env_steps * a.snapshots // a.env_steps) + 1
    n_mask = int(round(a.no_declare_frac * N))  # envs [0, n_mask) explore without declaring

    while env_steps < a.env_steps:
        set_curriculum()
        action = agent.act(obs)
        masking = n_mask > 0 and env_steps < a.no_declare_until * a.env_steps
        if masking:
            action[:n_mask, -1] = -1.0
        obs2, rew, done, info = env.step(action)
        logged = done.nonzero()[:, 0] >= n_mask if masking and info else slice(None)  # info rows = done envs, in order
        env_steps += N
        if env_steps >= next_refresh:  # swap a few sources; affected episodes are cut (marked done, not logged)
            env.install(pending, swap_slots)
            pool.installed(swap_slots, [k for k, _ in pending], env_steps)
            cut = torch.isin(env.slot, torch.tensor(swap_slots, device=dev))
            env.reset(cut.nonzero()[:, 0])
            obs2 = env._observe()
            done = done | cut
            swap_slots, keys = pool.next_swap(env_steps)
            pending = env.prefetch(keys)
            next_refresh += a.refresh_every
        priv2 = env.privileged()
        if info:
            for k in episodes:
                episodes[k].append(info[k][logged].float().cpu())
        if a.algo == "flashsac":
            agent.observe_reward(rew, done)
            agent.buffer.add_step(action, rew, done)
            agent.buffer.add_obs(obs2, priv2)
            if agent.buffer.size() >= agent.cfg.min_buffer:
                for _ in range(agent.cfg.updates_per_step):
                    upd_info.update(agent.update())
        else:
            if agent.record(obs, priv, action, rew, done):
                upd_info.update(agent.update(obs2, priv2))
        obs, priv = obs2, priv2

        if snap_k < a.snapshots and env_steps >= snap_k * a.env_steps / a.snapshots:
            save_policy(os.path.join(a.run_dir, f"snap_{snap_k}.pt"))
            snap_k += 1
        now = time.time()
        if now - last_log > a.log_every or env_steps >= a.env_steps:
            row = dict(env_steps=env_steps, time=now, fps=(env_steps - steps_at_log) / (now - last_log),
                       spawn_max=env.spawn_range[1], episodes=sum(len(v) for v in episodes["success"]))
            for k, v in episodes.items():
                if v:
                    row[k] = float(torch.cat(v).mean())
            row.update({k: float(v) for k, v in upd_info.items()})
            row.update(pool.stats(env))
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
            episodes = {k: [] for k in episodes}
            last_log, steps_at_log = now, env_steps
        if now - last_ckpt > a.ckpt_every:
            save(ckpt_path)
            last_ckpt = now

    save(ckpt_path)
    save_policy(os.path.join(a.run_dir, f"snap_{a.snapshots}.pt"))
    save_policy(os.path.join(a.run_dir, "policy.pt"))
    open(os.path.join(a.run_dir, "DONE"), "w").write(str(env_steps))
    print("done", env_steps, flush=True)


if __name__ == "__main__":
    main()
