"""Stage B PPO control: PPO with a habitat depth image (odorsim/depth_env.py, odorsim/rl/ppo_depth.py).

    python train_depth_ppo.py --seed 0 --run_dir runs/x

Everything except the learner matches train_depth.py --arm scratch: same env, sensor, stop rule, source
pool, mirror / gain augmentation, uniform 1-9 m spawn, privileged critic inputs and snapshot schedule.
PPO hyperparameters are the stage A PPO defaults (odorsim/rl/ppo.py; C_ppo used the same). The replay
reservoir and DrQ shifts are off-policy parts of the FlashSAC recipe and have no PPO counterpart.
Resumes from <run_dir>/ckpt.pt (the current rollout restarts).
"""
import argparse
import json
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from odorsim.depth_env import DepthEnv
from odorsim.rl.ppo import PPOConfig
from odorsim.rl.ppo_depth import DepthPPO
from odorsim.tasks import DEFAULT, TASKS, env_kwargs
from odorsim.vec_env import SPLITS, EnvConfig
from train import PoolScheduler


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensor", default="single_active")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default=DEFAULT, choices=sorted(TASKS), help="odorsim/tasks.py")
    ap.add_argument("--env_steps", type=float, default=30e6)
    ap.add_argument("--max_hours", type=float, default=1e9)
    ap.add_argument("--snapshots", type=int, default=8)
    ap.add_argument("--declare_ends", action=argparse.BooleanOptionalAction, default=True,
                    help="a false declaration ends the episode (the paper's stop rule)")
    ap.add_argument("--num_envs", type=int, default=1024)
    ap.add_argument("--depth_res", type=int, default=64)
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--refresh_every", type=float, default=1e6)
    ap.add_argument("--refresh_k", type=int, default=8)
    ap.add_argument("--pool_policy", default="scheduled", choices=["random", "scheduled"])
    ap.add_argument("--min_per_scene", type=int, default=2)
    ap.add_argument("--time_stride", type=int, default=2)
    ap.add_argument("--spawn_mode", default="uniform", choices=["uniform", "cell", "level"])
    ap.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gain", type=float, nargs=2, default=(0.5, 1.5))
    ap.add_argument("--algo_kw", nargs="*", default=[], help="PPOConfig overrides, e.g. entropy_coef=0.02")
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--log_every", type=float, default=60.0)
    ap.add_argument("--ckpt_every", type=float, default=600.0)
    return ap.parse_args()


def main():
    a = parse()
    os.makedirs(a.run_dir, exist_ok=True)
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    cfg = EnvConfig(**env_kwargs(a.task), sensor=a.sensor, num_envs=a.num_envs, num_slots=a.slots,
                    spawn_mode=a.spawn_mode, time_stride=a.time_stride, mirror=a.mirror, gain_range=tuple(a.gain),
                    declare_ends=a.declare_ends)
    t_setup = time.time()
    env = DepthEnv(cfg, SPLITS["train"], dev, seed=a.seed, depth_res=a.depth_res)
    pool = PoolScheduler(env, a, rng)
    N = a.num_envs
    kw = {}
    for s in a.algo_kw:
        k, v = s.split("=", 1)
        kw[k] = type(getattr(PPOConfig, k))(v)
    pcfg = PPOConfig(**kw)
    agent = DepthPPO(env.vec_dim, env.img_shape, env.priv_dim, env.act_dim, N, dev, pcfg, seed=a.seed)

    env_steps, wall = 0, 0.0
    ckpt_path = os.path.join(a.run_dir, "ckpt.pt")
    if os.path.exists(ckpt_path):
        sd = torch.load(ckpt_path, map_location=dev, weights_only=False)
        agent.load_state_dict(sd["agent"])
        env_steps, wall = sd["env_steps"], sd["wall"]
        rng = np.random.default_rng(a.seed + env_steps)
        pool.rng = rng
        print(f"resumed at {env_steps:.3g} env steps, {wall / 3600:.2f} h", flush=True)
    json.dump(dict(args=vars(a), env=asdict(cfg), algo=asdict(pcfg), obs_dim=env.obs_dim, act_dim=env.act_dim,
                   vec_dim=env.vec_dim, img_shape=env.img_shape),
              open(os.path.join(a.run_dir, "config.json"), "w"), indent=1)

    env.load_slots(pool.initial(env_steps))
    swap_slots, keys = pool.next_swap(env_steps)
    pending = env.prefetch(keys)
    next_refresh = env_steps + a.refresh_every
    snap_k = int(env_steps * a.snapshots // max(a.env_steps, 1)) + 1
    env.spawn_range = (cfg.spawn_min, cfg.spawn_max)
    env.reset()
    obs, priv = env._observe(), env.privileged()
    print(f"setup {time.time() - t_setup:.0f}s; vec {env.vec_dim} img {env.img_shape} act {env.act_dim}", flush=True)

    log_f = open(os.path.join(a.run_dir, "log.jsonl"), "a")
    episodes = {k: [] for k in ("success", "spl", "final_geo", "geo0", "length", "collisions", "declares")}
    last_log = last_ckpt = t_loop = time.time()
    wall0 = wall
    steps_at_log = env_steps
    upd_info = {}
    timers = {"step": 0.0, "record": 0.0, "render_wait": 0.0, "update": 0.0}

    def save_ckpt():
        torch.save(dict(agent=agent.state_dict(), env_steps=env_steps, wall=wall), ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def save_policy(path):
        torch.save(dict(policy=agent.policy_state(), sensor=a.sensor, depth=True, obs_dim=env.obs_dim, act_dim=env.act_dim,
                        priv_dim=env.priv_dim, env_steps=env_steps, wall=wall, pool_keys=list(env.slot_key)), path)

    while env_steps < a.env_steps and wall < a.max_hours * 3600:
        t0 = time.time()
        action = agent.act(obs)
        _, rew, done, info = env.step(action, defer=True)
        env_steps += N
        if env_steps >= next_refresh:  # swap a few sources; affected episodes are cut (marked done, not logged)
            env.install(pending, swap_slots)
            pool.installed(swap_slots, [k for k, _ in pending], env_steps)
            cut = torch.isin(env.slot, torch.tensor(swap_slots, device=dev))
            env.reset(cut.nonzero()[:, 0])
            done = done | cut
            swap_slots, keys = pool.next_swap(env_steps)
            pending = env.prefetch(keys)
            next_refresh += a.refresh_every
        env.render_start()  # rendering of the next observation overlaps storing this transition
        t1 = time.time()
        if info:
            for k in episodes:
                episodes[k].append(info[k].float().cpu())
        full = agent.record(obs, priv, action, rew, done)
        t2 = time.time()
        obs = env.finish()
        priv = env.privileged()
        t3 = time.time()
        if full:
            upd_info.update(agent.update(obs, priv))
        now = time.time()
        timers["step"] += t1 - t0
        timers["record"] += t2 - t1
        timers["render_wait"] += t3 - t2
        timers["update"] += now - t3
        wall = wall0 + (now - t_loop)

        if snap_k < a.snapshots and env_steps >= snap_k * a.env_steps / a.snapshots:
            save_policy(os.path.join(a.run_dir, f"snap_{snap_k}.pt"))
            snap_k += 1
        if now - last_log > a.log_every or env_steps >= a.env_steps:
            row = dict(env_steps=env_steps, time=now, wall=wall, fps=(env_steps - steps_at_log) / (now - last_log),
                       episodes=sum(len(v) for v in episodes["success"]))
            for k, v in episodes.items():
                if v:
                    row[k] = float(torch.cat(v).mean())
            row.update({k: float(v) for k, v in upd_info.items()})
            row.update({f"t_{k}": v / max(1e-9, sum(timers.values())) for k, v in timers.items()})
            row.update(pool.stats(env))
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
            episodes = {k: [] for k in episodes}
            timers = {k: 0.0 for k in timers}
            last_log, steps_at_log = now, env_steps
        if now - last_ckpt > a.ckpt_every:
            save_ckpt()
            last_ckpt = now

    save_ckpt()
    save_policy(os.path.join(a.run_dir, f"snap_{a.snapshots}.pt"))
    save_policy(os.path.join(a.run_dir, "policy.pt"))
    open(os.path.join(a.run_dir, "DONE"), "w").write(f"{env_steps} {wall:.0f}")
    print(f"done {env_steps} env steps, {wall / 3600:.2f} h", flush=True)
    env.close()


if __name__ == "__main__":
    main()
