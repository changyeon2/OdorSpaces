"""DAgger (Lee et al. 2020) and RMA phase 2 (Kumar et al. 2021) students of a privileged teacher (train_depth.py
--arm pteacher), on the stage B depth env. See odorsim/rl/teacher_student.py (Distiller).

    python train_distill.py --mode dagger|rma --teacher_run <pteacher run> --seed 0 --run_dir runs/x [--task ...]

The student acts on every env (its own state distribution, as DAgger); --beta0 > 0 lets the teacher act instead in
a share of the envs that decays linearly to 0 over --beta_frac of training. Every visited state goes into a FIFO
dataset (--dataset states, on the GPU); each env step is followed by --updates_per_step supervised updates on
uniform batches, labelled by the frozen teacher at update time. The env settings (pool, augmentation, stop rule)
are the teacher's. Snapshots snap_1 ... snap_<n> at k/n of --env_steps (val selection as every row); resumes from
ckpt.pt (the dataset is not saved).
"""
import argparse
import json
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from odorsim.depth_env import DepthEnv
from odorsim.rl.teacher_student import Distiller, Teacher, priv_features
from odorsim.tasks import TASKS, env_kwargs
from odorsim.vec_env import SPLITS, EnvConfig
from train import PoolScheduler


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dagger", "rma"], required=True)
    ap.add_argument("--teacher_run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--env_steps", type=float, default=10e6)
    ap.add_argument("--max_hours", type=float, default=1e9)
    ap.add_argument("--snapshots", type=int, default=8)
    ap.add_argument("--dataset", type=int, default=1_000_000, help="FIFO dataset size (states)")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--updates_per_step", type=int, default=2)
    ap.add_argument("--min_dataset", type=int, default=100_000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--latent_coef", type=float, default=1.0)
    ap.add_argument("--beta0", type=float, default=0.0)
    ap.add_argument("--beta_frac", type=float, default=0.2)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--log_every", type=float, default=60.0)
    ap.add_argument("--ckpt_every", type=float, default=600.0)
    return ap.parse_args()


class StateBuffer:
    """FIFO of states on the GPU: vector obs (f16), depth image (uint8), privileged e (f16)."""

    def __init__(self, cap, vec_dim, img_shape, e_dim, device):
        self.cap, self.n, self.i = cap, 0, 0
        self.vec = torch.zeros((cap, vec_dim), dtype=torch.float16, device=device)
        self.img = torch.zeros((cap,) + tuple(img_shape), dtype=torch.uint8, device=device)
        self.e = torch.zeros((cap, e_dim), dtype=torch.float16, device=device)

    def add(self, vec, img, e):
        B = len(vec)
        idx = (self.i + torch.arange(B, device=vec.device)) % self.cap
        self.vec[idx], self.img[idx], self.e[idx] = vec.half(), img, e.half()
        self.i = (self.i + B) % self.cap
        self.n = min(self.n + B, self.cap)

    def sample(self, B, gen):
        idx = torch.randint(0, self.n, (B,), device=self.vec.device, generator=gen)
        return self.vec[idx].float(), self.img[idx], self.e[idx].float()


def main():
    a = parse()
    os.makedirs(a.run_dir, exist_ok=True)
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    tc = json.load(open(os.path.join(a.teacher_run, "config.json")))
    ta = tc["args"]
    assert ta["arm"] == "pteacher", "--teacher_run must be a train_depth.py --arm pteacher run"
    for k in ("slots", "refresh_every", "refresh_k", "pool_policy", "min_per_scene"):
        setattr(a, k, ta[k])  # PoolScheduler reads these
    task = ta["task"]
    cfg = EnvConfig(**env_kwargs(task), sensor=ta["sensor"], num_envs=ta["num_envs"], num_slots=ta["slots"],
                    spawn_mode=ta["spawn_mode"], time_stride=ta["time_stride"], mirror=ta["mirror"],
                    gain_range=tuple(ta["gain"]), declare_ends=ta["declare_ends"])
    t_setup = time.time()
    env = DepthEnv(cfg, SPLITS["train"], dev, seed=a.seed, depth_res=ta["depth_res"])
    pool = PoolScheduler(env, a, rng)
    N = cfg.num_envs
    tp = torch.load(os.path.join(a.teacher_run, "policy.pt"), map_location=dev, weights_only=False)
    teacher = Teacher(tp["policy"], tc["algo"], env.act_dim, dev)

    def privileged_e():
        return priv_features(env, ta["priv"])

    e_dim = privileged_e().shape[1]
    assert e_dim == tp["policy"]["e_dim"], (e_dim, tp["policy"]["e_dim"])
    dist = Distiller(teacher, env.vec_dim, env.act_dim, dev, mode=a.mode, lr=a.lr, latent_coef=a.latent_coef,
                     seed=a.seed)
    data = StateBuffer(a.dataset, env.vec_dim, env.img_shape, e_dim, dev)
    gen = torch.Generator(device=dev).manual_seed(a.seed + 5)

    env_steps, wall = 0, 0.0
    ckpt_path = os.path.join(a.run_dir, "ckpt.pt")
    if os.path.exists(ckpt_path):
        sd = torch.load(ckpt_path, map_location=dev, weights_only=False)
        dist.load_state_dict(sd["student"])
        env_steps, wall = sd["env_steps"], sd["wall"]
        pool.rng = np.random.default_rng(a.seed + env_steps)
        print(f"resumed at {env_steps:.3g} env steps, {wall / 3600:.2f} h", flush=True)
    json.dump(dict(args=vars(a), teacher_args=ta, env=asdict(cfg), algo=tc["algo"], obs_dim=env.obs_dim,
                   act_dim=env.act_dim, vec_dim=env.vec_dim, img_shape=env.img_shape, e_dim=e_dim),
              open(os.path.join(a.run_dir, "config.json"), "w"), indent=1)

    env.load_slots(pool.initial(env_steps))
    swap_slots, keys = pool.next_swap(env_steps)
    pending = env.prefetch(keys)
    next_refresh = env_steps + a.refresh_every
    snap_k = int(env_steps * a.snapshots // max(a.env_steps, 1)) + 1
    env.spawn_range = (cfg.spawn_min, cfg.spawn_max)
    env.reset()
    obs, e = env._observe(), privileged_e()
    print(f"setup {time.time() - t_setup:.0f}s; vec {env.vec_dim} img {env.img_shape} e {e_dim} mode {a.mode}", flush=True)

    log_f = open(os.path.join(a.run_dir, "log.jsonl"), "a")
    episodes = {k: [] for k in ("success", "spl", "final_geo", "geo0", "length", "collisions", "declares")}
    last_log = last_ckpt = t_loop = time.time()
    wall0, steps_at_log = wall, env_steps
    upd = {}

    def save_ckpt():
        torch.save(dict(student=dist.state_dict(), env_steps=env_steps, wall=wall), ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def save_policy(path):
        torch.save(dict(policy=dist.policy_state(), sensor=ta["sensor"], depth=True, obs_dim=env.obs_dim,
                        act_dim=env.act_dim, priv_dim=env.priv_dim, env_steps=env_steps, wall=wall), path)

    while env_steps < a.env_steps and wall < a.max_hours * 3600:
        vec, img = obs[:, :env.vec_dim], (obs[:, env.vec_dim:] * 255.0).round().to(torch.uint8).view(-1, *env.img_shape)
        data.add(vec, img, e)
        action = dist.act(vec, img)
        beta = a.beta0 * max(0.0, 1.0 - env_steps / max(1.0, a.beta_frac * a.env_steps))
        if beta > 0:
            k = int(round(beta * N))
            action[:k] = teacher.label(vec[:k], img[:k], e[:k])[0]
        _, _, done, info = env.step(action, defer=True)
        env_steps += N
        if env_steps >= next_refresh:
            env.install(pending, swap_slots)
            pool.installed(swap_slots, [k for k, _ in pending], env_steps)
            cut = torch.isin(env.slot, torch.tensor(swap_slots, device=dev))
            env.reset(cut.nonzero()[:, 0])
            swap_slots, keys = pool.next_swap(env_steps)
            pending = env.prefetch(keys)
            next_refresh += a.refresh_every
        env.render_start()
        if info:
            for k in episodes:
                episodes[k].append(info[k].float().cpu())
        if data.n >= a.min_dataset:
            for _ in range(a.updates_per_step):
                upd = dist.update(*data.sample(a.batch, gen))
        obs = env.finish()
        e = privileged_e()
        now = time.time()
        wall = wall0 + (now - t_loop)
        if snap_k < a.snapshots and env_steps >= snap_k * a.env_steps / a.snapshots:
            save_policy(os.path.join(a.run_dir, f"snap_{snap_k}.pt"))
            snap_k += 1
        if now - last_log > a.log_every or env_steps >= a.env_steps:
            row = dict(env_steps=env_steps, time=now, wall=wall, fps=(env_steps - steps_at_log) / (now - last_log),
                       episodes=sum(len(v) for v in episodes["success"]), beta=beta, dataset=data.n)
            for k, v in episodes.items():
                if v:
                    row[k] = float(torch.cat(v).mean())
            row.update({k: float(v) for k, v in upd.items()})
            row.update(pool.stats(env))
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
            episodes = {k: [] for k in episodes}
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
