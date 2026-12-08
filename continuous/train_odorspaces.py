"""Train the OdorSpaces paper's method (odorsim/odorspaces_method.py) on the batched env, as a Stage A baseline.

    python train_odorspaces.py --seed 0 --run_dir runs/cy

Budget as in the original config: 30M actions (40000 updates x 5 envs x 150 steps there; here
240 envs x 150 steps per update, 48 minibatches of 5 envs = the original 750-transition minibatch).
Fixed curriculum: 16 stages 1.5 -> 9.0 m, equal numbers of updates each.
--depth: stage B, the original 128x128 habitat depth and VisualCNN (odorsim/depth_env.GridDepthEnv) instead of 32 ranges.
Policy snapshots snap_1.pt ... snap_<n>.pt at k/n of the updates (n = --snapshots, 8 as the original ckpt.10 ... ckpt.80, the
ones the original val selection looks at); snap_<n>.pt is the final policy (policy.pt).
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from odorsim.odorspaces_method import OSPPO, GridEnv
from odorsim.tasks import DEFAULT, TASKS, env_kwargs
from odorsim.vec_env import SPLITS, EnvConfig
from train import PoolScheduler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default=DEFAULT, choices=sorted(TASKS), help="odorsim/tasks.py")
    ap.add_argument("--env_steps", type=float, default=30e6, help="total actions")
    ap.add_argument("--num_envs", type=int, default=240)
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--refresh_every", type=float, default=1e6)
    ap.add_argument("--refresh_k", type=int, default=4)
    ap.add_argument("--pool_policy", default="random", choices=["random", "scheduled"])
    ap.add_argument("--min_per_scene", type=int, default=2)
    ap.add_argument("--time_stride", type=int, default=1)
    ap.add_argument("--depth", action="store_true")
    ap.add_argument("--max_hours", type=float, default=1e9)
    ap.add_argument("--snapshots", type=int, default=8)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--log_every", type=float, default=60.0)
    ap.add_argument("--ckpt_every", type=float, default=600.0)
    a = ap.parse_args()
    os.makedirs(a.run_dir, exist_ok=True)
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    cfg = EnvConfig(**env_kwargs(a.task), num_envs=a.num_envs, num_slots=a.slots, start_mode="threshold",
                    time_stride=a.time_stride)
    if a.depth:
        from odorsim.depth_env import GridDepthEnv
        env = GridDepthEnv(cfg, SPLITS["train"], dev, seed=a.seed)
    else:
        env = GridEnv(cfg, SPLITS["train"], dev, seed=a.seed)
    pool = PoolScheduler(env, a, rng)
    N, T = a.num_envs, 150
    U = int(a.env_steps // (N * T))
    agent = OSPPO(env.obs_dim, N, U, dev, num_steps=T, num_mini_batch=N // 5, seed=a.seed, depth="cnn" if a.depth else "rays",
                  gas_dim=20 * env.wait)
    env_steps, wall = 0, 0.0
    ckpt_path = os.path.join(a.run_dir, "ckpt.pt")
    if os.path.exists(ckpt_path):
        sd = torch.load(ckpt_path, map_location=dev, weights_only=False)
        agent.load_state_dict(sd["agent"])
        env_steps, wall = sd["env_steps"], sd.get("wall", 0.0)
        rng = np.random.default_rng(a.seed + env_steps)
        pool.rng = rng
        print(f"resumed at {env_steps:.3g} actions", flush=True)
    json.dump(dict(args=vars(a), algo="odorspaces", updates=U, obs_dim=env.obs_dim),
              open(os.path.join(a.run_dir, "config.json"), "w"), indent=1)
    env.load_slots(pool.initial(env_steps))
    swap_slots, keys = pool.next_swap(env_steps)
    pending = env.prefetch(keys)
    next_refresh = env_steps + a.refresh_every

    def set_stage():
        stage = min(15, int(16 * agent.updates / U))
        dist = 1.5 + 0.5 * stage
        env.spawn_range = (dist - 0.25, dist + 0.25)

    set_stage()
    env.reset()
    agent.start(env._observe())
    log_f = open(os.path.join(a.run_dir, "log.jsonl"), "a")
    keys_ep = ("success", "spl", "final_geo", "geo0", "length", "collisions", "declares", "time")
    log_name = {"time": "ep_time"}  # "time" in the log row is wall-clock
    episodes = {k: [] for k in keys_ep}
    last_log = last_ckpt = t_loop = time.time()
    wall0 = wall
    steps_at_log = env_steps
    upd_info = {}

    def save():
        torch.save(dict(agent=agent.state_dict(), env_steps=env_steps, wall=wall), ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def save_policy(path):
        torch.save(dict(policy={"algo": "odorspaces", "net": agent.net.state_dict(), "depth": "cnn" if a.depth else "rays",
                                 "gas_dim": agent.net.gas_dim},
                        sensor="odorspaces", depth=a.depth, obs_dim=env.obs_dim, act_dim=4, priv_dim=0, env_steps=env_steps,
                        wall=wall, updates=agent.updates, pool_keys=list(env.slot_key)), path)

    snap_k = agent.updates * a.snapshots // U + 1

    while agent.updates < U and wall < a.max_hours * 3600:
        action = agent.act()
        obs, rew, done, info = env.step(action)
        env_steps += N
        if env_steps >= next_refresh:
            env.install(pending, swap_slots)
            pool.installed(swap_slots, [k for k, _ in pending], env_steps)
            cut = torch.isin(env.slot, torch.tensor(swap_slots, device=dev))
            env.reset(cut.nonzero()[:, 0])
            obs = env._observe()
            done = done | cut
            swap_slots, keys = pool.next_swap(env_steps)
            pending = env.prefetch(keys)
            next_refresh += a.refresh_every
        if info:
            for k in keys_ep:
                episodes[k].append(info[k].float().cpu())
        if agent.record(obs, rew, done):
            upd_info = agent.update()
            set_stage()
            if snap_k < a.snapshots and agent.updates >= snap_k * U / a.snapshots:
                save_policy(os.path.join(a.run_dir, f"snap_{snap_k}.pt"))
                snap_k += 1
        now = time.time()
        wall = wall0 + (now - t_loop)
        if now - last_log > a.log_every or agent.updates >= U:
            row = dict(env_steps=env_steps, time=now, wall=wall, fps=(env_steps - steps_at_log) / (now - last_log),
                       spawn_max=env.spawn_range[1], updates=agent.updates,
                       episodes=sum(len(v) for v in episodes["success"]))
            for k, v in episodes.items():
                if v:
                    row[log_name.get(k, k)] = float(torch.cat(v).mean())
            row.update({k: float(v) for k, v in upd_info.items()})
            row.update(pool.stats(env))
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
            episodes = {k: [] for k in keys_ep}
            last_log, steps_at_log = now, env_steps
        if now - last_ckpt > a.ckpt_every:
            save()
            last_ckpt = now

    save()
    save_policy(os.path.join(a.run_dir, f"snap_{a.snapshots}.pt"))
    save_policy(os.path.join(a.run_dir, "policy.pt"))
    open(os.path.join(a.run_dir, "DONE"), "w").write(f"{env_steps} {wall:.0f}")
    print("done", env_steps, flush=True)
    if a.depth:
        env.close()


if __name__ == "__main__":
    main()
