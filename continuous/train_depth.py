"""Stage B training: FlashSAC with a habitat depth image (odorsim/depth_env.py, odorsim/rl/flashsac_depth.py).

    python train_depth.py --arm scratch|init|teacher [--stage_a <stage A run dir>] --seed 0 --run_dir runs/x

Arms: scratch (random init); init (stage A actor / critic weights, scan inputs dropped);
teacher (random init + decaying behaviour cloning towards the stage A actor, which sees the
navmesh scan instead of depth). Teacher-student arms (odorsim/rl/teacher_student.py): pteacher (the privileged
teacher: its actor also sees z = mu(e), e = --priv); aacd (actor from scratch, critic from --teacher_run);
arma (the RMA student of --rma_run fine-tuned with RL, critic from --teacher_run); kick (aacd + kickstarting: the
actor loss adds a decaying BC term towards the --teacher_run teacher's action, --bc_coef / --bc_frac); aacd / kick with
--stage_a start the actor from stage A (as init) and the critic from the teacher. DAgger and RMA: train_distill.py. Training stops at --env_steps or --max_hours of loop wall time,
whichever comes first. Policy snapshots snap_1.pt ... snap_<n>.pt are written at k/n of --env_steps
(n = --snapshots, 8 as the paper's checkpoints for val selection); snap_<n>.pt is the final policy (policy.pt).
--env_steps 0 with --arm init writes the stage A policy converted to the depth input (scan columns dropped,
depth columns zero) as policy.pt and snap_<n>.pt; --stage_a_policy picks a stage A snapshot instead of ckpt.pt.
Resumes from <run_dir>/ckpt.pt (the replay buffer is not saved).
"""
import argparse
import json
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from odorsim.depth_env import DepthEnv
from odorsim.rl.flashsac import Actor, FlashSACConfig
from odorsim.rl.flashsac_depth import DepthFlashSAC, init_from_stage_a
from odorsim.rl.teacher_student import PRIV_SETS, Teacher, TSFlashSAC, make_phi, priv_features
from odorsim.rl.local_dir import LocalDirFlashSAC
from odorsim.rl.world_dir import WorldDirFlashSAC
from odorsim.tasks import DEFAULT, TASKS, env_kwargs
from odorsim.vec_env import SPLITS, EnvConfig
from train import PoolScheduler


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["scratch", "init", "teacher", "pteacher", "aacd", "arma", "kick"], required=True)
    ap.add_argument("--priv", default="gas", choices=list(PRIV_SETS),
                    help="teacher-student arms: e = the 3D gas patch now and ahead (env.gas_patch) [+ geodesic distance]")
    ap.add_argument("--z_dim", type=int, default=16)
    ap.add_argument("--teacher_run", default=None, help="aacd / arma: the pteacher run (critic, encoder, temperature)")
    ap.add_argument("--rma_run", default=None, help="arma: the RMA student run (train_distill.py --mode rma)")
    ap.add_argument("--stage_a", default=None, help="stage A FlashSAC run dir (ckpt.pt, policy.pt, config.json)")
    ap.add_argument("--sensor", default="single_active")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default=DEFAULT, choices=sorted(TASKS), help="odorsim/tasks.py")
    ap.add_argument("--env_steps", type=float, default=20e6)
    ap.add_argument("--max_hours", type=float, default=1e9)
    ap.add_argument("--snapshots", type=int, default=8)
    ap.add_argument("--stage_a_policy", default=None,
                    help="init from this stage A policy file (actor only, for --env_steps 0) instead of ckpt.pt")
    ap.add_argument("--declare_ends", action=argparse.BooleanOptionalAction, default=True,
                    help="a false declaration ends the episode (the paper's stop rule)")
    ap.add_argument("--no_declare_frac", type=float, default=0.0,
                    help="exploration only: this share of the envs never executes a declare (the stored action is the "
                         "executed one; env rules unchanged); their episodes are left out of the training log")
    ap.add_argument("--no_declare_until", type=float, default=0.5, help="share of training with --no_declare_frac on")
    ap.add_argument("--num_envs", type=int, default=1024)
    ap.add_argument("--depth_res", type=int, default=64)
    ap.add_argument("--bc_coef", type=float, default=1.0)
    ap.add_argument("--bc_frac", type=float, default=0.5)
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--refresh_every", type=float, default=1e6)
    ap.add_argument("--refresh_k", type=int, default=8)
    ap.add_argument("--pool_policy", default="scheduled", choices=["random", "scheduled"])
    ap.add_argument("--min_per_scene", type=int, default=2)
    ap.add_argument("--aux", default="none", choices=["none", "patch", "patch_src"],
                    help="auxiliary targets for the actor (training only; see aux_targets)")
    ap.add_argument("--aux_coef", type=float, default=1.0)
    ap.add_argument("--scene_adv", type=float, default=0.0,
                    help="E4: weight of a gradient-reversed scene-ID classifier on the depth features (0 = off)")
    ap.add_argument("--snap_agent", action="store_true", help="snapshots also hold the critic / encoders (D5)")
    ap.add_argument("--holdout_sources", type=float, default=0.0,
                    help="diagnostic: never train on this share of each train scene's sources (vec_env.heldout_source)")
    ap.add_argument("--train_to_end", action="store_true",
                    help="E8: training episodes also run until the gas recording ends (as evaluation), not max_steps")
    ap.add_argument("--coarse_crop", type=int, default=0, help="E2: coarse egocentric gas-map crop (cells; 0 = off)")
    ap.add_argument("--coarse_res", type=float, default=2.0)
    ap.add_argument("--mem_traces", action="store_true", help="Section 10: memory traces of the inlet reading")
    ap.add_argument("--mem_map", action="store_true", help="Section 10: gas-map std / recency / background channels")
    ap.add_argument("--world", default="none", choices=["none", "obs", "expo", "local"],
                    help="Section 12: direction world model (odorsim/rl/world_dir.py): its output as an observation, "
                         "or EXPO-style base actions + edit policy + on-the-fly selection")
    ap.add_argument("--expo_n", type=int, default=8, help="--world expo: directions sampled per state")
    ap.add_argument("--expo_beta", type=float, default=0.5, help="--world expo: largest edit per motion dim")
    ap.add_argument("--expo_act", default="otf", choices=["otf", "policy", "student"],
                    help="--world expo rollouts: on-the-fly argmax of the privileged critic, the edit policy, or the "
                         "on-the-fly argmax of the student critic (needs --expo_sel student)")
    ap.add_argument("--expo_sel", default="none", choices=["none", "student"],
                    help="--world expo: also learn an unprivileged critic (regressed to the privileged one) that picks "
                         "among deterministic candidates at evaluation")
    ap.add_argument("--ldir_k", type=int, default=8, help="--world local: directions of the local next-step model")
    ap.add_argument("--ldir_temp", type=float, default=0.5, help="--world local: softmax temperature over standardized values")
    ap.add_argument("--ldir_sel", default="value", choices=["value", "random"],
                    help="--world local ablation: choose the direction by N's values or uniformly at random")
    ap.add_argument("--ldir_base", default="pursuit", choices=["pursuit", "none"],
                    help="--world local ablation: none = no base action (full-range actor that reads N's features)")
    ap.add_argument("--ldir_feat", action=argparse.BooleanOptionalAction, default=True,
                    help="--world local ablation: --no-ldir_feat hides N's values from the edit actor")
    ap.add_argument("--arm_radius", type=float, default=0.5, help="arm_active: inlet distance from the robot's axis (m)")
    ap.add_argument("--lock_dims", type=int, nargs="*", default=[],
                    help="ablation: action dims held at 0 in training and evaluation (3 = arm straight ahead, 2 = mid height)")
    ap.add_argument("--time_stride", type=int, default=2)
    ap.add_argument("--spawn_mode", default="uniform", choices=["uniform", "cell", "level"])
    ap.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gain", type=float, nargs=2, default=(0.5, 1.5))
    ap.add_argument("--algo_kw", nargs="*", default=["reservoir_frac=0.15", "buffer_bytes=10e9"])
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--log_every", type=float, default=60.0)
    ap.add_argument("--ckpt_every", type=float, default=600.0)
    return ap.parse_args()


def main():
    a = parse()
    TS = a.arm in ("pteacher", "aacd", "arma", "kick")
    assert a.arm in ("scratch", "pteacher") or a.stage_a or TS, "--stage_a is required for init / teacher"
    assert a.arm not in ("aacd", "arma", "kick") or a.teacher_run, "--teacher_run is required for aacd / arma / kick"
    assert a.arm != "arma" or a.rma_run, "--rma_run is required for arma"
    os.makedirs(a.run_dir, exist_ok=True)
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    cfg = EnvConfig(**env_kwargs(a.task), sensor=a.sensor, num_envs=a.num_envs, num_slots=a.slots,
                    spawn_mode=a.spawn_mode, time_stride=a.time_stride, mirror=a.mirror, gain_range=tuple(a.gain),
                    declare_ends=a.declare_ends, run_to_end=a.train_to_end, coarse_crop=a.coarse_crop,
                    coarse_res=a.coarse_res, mem_traces=a.mem_traces, mem_map=a.mem_map, arm_radius=a.arm_radius,
                    lock_dims=tuple(a.lock_dims))
    t_setup = time.time()
    env = DepthEnv(cfg, SPLITS["train"], dev, seed=a.seed, depth_res=a.depth_res)
    pool = PoolScheduler(env, a, rng)
    N = a.num_envs
    kw = {}
    for s in a.algo_kw:
        k, v = s.split("=", 1)
        kw[k] = type(getattr(FlashSACConfig, k))(v)
    fcfg = FlashSACConfig(**kw)
    total_updates = int(a.env_steps / N * fcfg.updates_per_step)
    def privileged():
        base = env.privileged()
        if a.world != "none":  # labels for the direction world model (training only, never a policy input)
            gd, near = env.geo_direction()
            return torch.cat([base, gd, near[:, None].float()], 1)
        if not TS:
            return base
        return torch.cat([base, priv_features(env, a.priv)], 1)

    priv_dim = privileged().shape[1]

    def aux_targets():
        """--aux (training only, never a policy input): the local gas patch the 3x3 teacher sees [+ the source direction
        in the agent frame, log geodesic distance, within 1 m], predicted from the actor's last hidden layer."""
        if a.aux == "none":
            return None
        out = [env.gas_patch(**PRIV_SETS["gas_local"])]
        if a.aux == "patch_src":
            base = env.privileged()
            geo = base[:, 5:6] * 10
            out += [base[:, 2:4], torch.log(geo + 0.1), (geo < 1.0).float()]
        return torch.cat(out, 1)

    def scene_of_env():
        """--scene_adv: training-scene index of each env (training only)."""
        if not a.scene_adv:
            return None
        slot_scene = torch.tensor([env.scenes.index(k[0]) if k else 0 for k in env.slot_key], device=dev)
        return slot_scene[env.slot]

    aux_dims = ()
    if a.aux != "none":
        assert not TS, "--aux is for the scratch / init / teacher arms"
        aux_dims = (aux_targets().shape[1] - (4 if a.aux == "patch_src" else 0),) + ((2, 1, 1) if a.aux == "patch_src" else ())
    assert not (TS and a.scene_adv), "--scene_adv is for the scratch / init / teacher arms"
    if TS:
        mode = {"pteacher": "teacher", "aacd": "plain", "arma": "student", "kick": "plain"}[a.arm]
        phi, rma, guide = None, None, None
        if a.arm == "kick":
            tp = torch.load(os.path.join(a.teacher_run, "policy.pt"), map_location=dev, weights_only=False)["policy"]
            tcfg = json.load(open(os.path.join(a.teacher_run, "config.json")))["algo"]
            guide = Teacher(tp, tcfg, env.act_dim, dev)
        if a.arm == "arma":
            rma = torch.load(os.path.join(a.rma_run, "policy.pt"), map_location=dev, weights_only=False)["policy"]
            phi = make_phi(rma["vec_dim"], rma["feat_dim"], rma["z_dim"])
            phi.load_state_dict(rma["phi"])
            a.z_dim = rma["z_dim"]
        agent = TSFlashSAC(env.vec_dim, env.img_shape, priv_dim, env.act_dim, N, total_updates, dev, fcfg,
                           seed=a.seed, mode=mode, z_dim=a.z_dim, e_dim=priv_dim - env.priv_dim, phi=phi, guide=guide,
                           bc_coef=a.bc_coef, bc_frac=a.bc_frac)
        if a.arm in ("aacd", "arma", "kick"):
            tsd = torch.load(os.path.join(a.teacher_run, "ckpt.pt"), map_location=dev, weights_only=False)["agent"]
            agent.load_critic_from(tsd)
        if a.arm in ("aacd", "kick") and a.stage_a:  # + init: the actor from stage A, the critic from the teacher
            sd = torch.load(os.path.join(a.stage_a, "ckpt.pt"), map_location=dev, weights_only=False)["agent"]
            init_from_stage_a(agent, {"actor": sd["actor"]}, env.scan_lo, env.scan_hi, env.teacher_dim, actor_only=True,
                              extra=env.extra_dim)
        if rma is not None:
            agent.actor.load_state_dict(rma["actor"])
            agent.enc.load_state_dict(rma["enc"])
    elif a.world == "local":
        assert a.arm == "scratch", "--world is implemented for the scratch arm"
        agent = LocalDirFlashSAC(env.vec_dim, env.img_shape, priv_dim, env.act_dim, N, total_updates, dev, fcfg,
                                 seed=a.seed, k=a.ldir_k, beta=a.expo_beta, temp=a.ldir_temp,
                                 w_turn=cfg.w_max * cfg.dt, active_height=env.act_dim - 3, sel=a.ldir_sel,
                                 base_mode=a.ldir_base, feat=a.ldir_feat)
    elif a.world != "none":
        assert a.arm == "scratch", "--world is implemented for the scratch arm"
        agent = WorldDirFlashSAC(env.vec_dim, env.img_shape, priv_dim, env.act_dim, N, total_updates, dev, fcfg,
                                 seed=a.seed, mode=a.world, n_samples=a.expo_n, beta=a.expo_beta, act_mode=a.expo_act, sel=a.expo_sel,
                                 w_turn=cfg.w_max * cfg.dt, active_height=env.act_dim - 3)
    else:
        agent = DepthFlashSAC(env.vec_dim, env.img_shape, env.priv_dim, env.act_dim, N, total_updates, dev, fcfg,
                              seed=a.seed, teacher=a.arm == "teacher", bc_coef=a.bc_coef, bc_frac=a.bc_frac,
                              aux_dims=aux_dims, aux_coef=a.aux_coef,
                              scene_classes=len(env.scenes) if a.scene_adv else 0, adv_coef=a.scene_adv)
    teacher = None
    if a.arm == "init" and a.stage_a_policy:
        actor = torch.load(a.stage_a_policy, map_location=dev, weights_only=False)["policy"]["actor"]
        init_from_stage_a(agent, {"actor": actor}, env.scan_lo, env.scan_hi, env.teacher_dim, actor_only=True,
                              extra=env.extra_dim)
    elif a.arm == "init":
        sd = torch.load(os.path.join(a.stage_a, "ckpt.pt"), map_location=dev, weights_only=False)["agent"]
        init_from_stage_a(agent, sd, env.scan_lo, env.scan_hi, env.teacher_dim, extra=env.extra_dim)
    if a.arm == "teacher":
        pa = torch.load(os.path.join(a.stage_a, "policy.pt"), map_location=dev, weights_only=False)
        ca = json.load(open(os.path.join(a.stage_a, "config.json")))["algo"]
        assert pa["obs_dim"] == env.teacher_dim, (pa["obs_dim"], env.teacher_dim)
        teacher = Actor(pa["obs_dim"], ca["actor_hidden"], pa["act_dim"], ca["actor_blocks"]).to(dev)
        teacher.load_state_dict(pa["policy"]["actor"])
        teacher.eval()

    def teacher_act():
        with torch.no_grad():
            return torch.tanh(teacher.mean_std(env.teacher_obs(), training=False)[0])

    env_steps, wall = 0, 0.0
    ckpt_path = os.path.join(a.run_dir, "ckpt.pt")
    if os.path.exists(ckpt_path):
        sd = torch.load(ckpt_path, map_location=dev, weights_only=False)
        agent.load_state_dict(sd["agent"])
        env_steps, wall = sd["env_steps"], sd["wall"]
        rng = np.random.default_rng(a.seed + env_steps)
        pool.rng = rng
        print(f"resumed at {env_steps:.3g} env steps, {wall / 3600:.2f} h", flush=True)
    json.dump(dict(args=vars(a), env=asdict(cfg), algo=asdict(fcfg), obs_dim=env.obs_dim, act_dim=env.act_dim,
                   vec_dim=env.vec_dim, img_shape=env.img_shape, priv_dim=priv_dim),
              open(os.path.join(a.run_dir, "config.json"), "w"), indent=1)

    env.load_slots(pool.initial(env_steps))
    swap_slots, keys = pool.next_swap(env_steps)
    pending = env.prefetch(keys)
    next_refresh = env_steps + a.refresh_every
    snap_k = int(env_steps * a.snapshots // max(a.env_steps, 1)) + 1
    env.spawn_range = (cfg.spawn_min, cfg.spawn_max)
    env.reset()
    obs, priv = env._observe(), privileged()
    agent.store_obs(obs, priv, aux=aux_targets(), scene=scene_of_env())
    t_act = teacher_act() if teacher is not None else None
    print(f"setup {time.time() - t_setup:.0f}s; vec {env.vec_dim} img {env.img_shape} act {env.act_dim}", flush=True)

    log_f = open(os.path.join(a.run_dir, "log.jsonl"), "a")
    episodes = {k: [] for k in ("success", "spl", "final_geo", "geo0", "length", "collisions", "declares")}
    last_log = last_ckpt = t_loop = time.time()
    wall0 = wall
    steps_at_log = env_steps
    upd_info = {}
    timers = {"step": 0.0, "update": 0.0, "render_wait": 0.0}

    def save_ckpt():
        torch.save(dict(agent=agent.state_dict(), env_steps=env_steps, wall=wall), ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def save_policy(path):
        extra = {}
        if a.snap_agent:  # critic, target, encoders, temperature, reward scale: validation TD error per snapshot (D5)
            extra["agent"] = {k: v for k, v in agent.state_dict().items() if not k.startswith(("opt_", "scheds", "scaler"))}
        torch.save(dict(policy=agent.policy_state(), sensor=a.sensor, depth=True, obs_dim=env.obs_dim, act_dim=env.act_dim,
                        priv_dim=priv_dim, env_steps=env_steps, wall=wall, pool_keys=list(env.slot_key), **extra), path)

    n_mask = int(round(a.no_declare_frac * N))  # envs [0, n_mask) explore without declaring
    while env_steps < a.env_steps and wall < a.max_hours * 3600:
        t0 = time.time()
        action = agent.act(obs, priv) if TS or a.world == "expo" else agent.act(obs)
        masking = n_mask > 0 and env_steps < a.no_declare_until * a.env_steps
        if masking:
            action[:n_mask, -1] = -1.0
        _, rew, done, info = env.step(action, defer=True)
        logged = done.nonzero()[:, 0] >= n_mask if masking and info else slice(None)  # info rows = done envs, in order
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
        env.render_start()  # rendering of the next observation overlaps the updates below
        t1 = time.time()
        if info:
            for k in episodes:
                episodes[k].append(info[k][logged].float().cpu())
        agent.observe_reward(rew, done)
        agent.buffer.add_step(action, rew, done, **({"teacher": t_act} if teacher is not None else {}))
        if agent.buffer.size() >= agent.cfg.min_buffer:
            for _ in range(agent.cfg.updates_per_step):
                upd_info.update(agent.update())
        t2 = time.time()
        obs = env.finish()
        priv = privileged()
        agent.store_obs(obs, priv, aux=aux_targets(), scene=scene_of_env())
        if teacher is not None:
            t_act = teacher_act()
        now = time.time()
        timers["step"] += t1 - t0
        timers["update"] += t2 - t1
        timers["render_wait"] += now - t2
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
