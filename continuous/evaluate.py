"""Evaluate trained policies on a fixed episode set (same spawns, yaws and sources for every policy).

    python evaluate.py --runs runs/a runs/b --split test

Writes <run>/eval_<split>.json (summary) and eval_<split>.npz (per episode).
Stage B policies (train_depth.py, train_depth_ppo.py, train_odorspaces.py --depth) run in the habitat depth envs;
--policy snap_3.pt evaluates a training snapshot (tag eval_<split>_snap_3).

--paper runs the OdorSpaces main-table protocol instead (eval_paper.json / .npz), as the original code does:
- episodes: data/paper_episodes.json for propane, data/paper_episodes_methanol_pool_fire.json for the fire task
  (scripts/build_paper_episodes.py; each run's task is in its config.json): for each of the paper's 3 eval seeds, its
  40 val and 40 test episodes (same sources and spawn distances), spawned on a node of the original 0.5 m graph
  with a heading from 4 and the original threshold start frame; one episode each;
- rules: a false declaration ends the episode; every policy runs until the gas recording ends;
- checkpoint selection: every snapshot snap_1 ... snap_8 (the paper's 8 checkpoints) is run on that seed's val
  episodes; the one with the highest val SPL (ties: the later one) is run on that seed's test episodes;
- metrics: SPL %, success % and final geodesic distance on test, mean +- sample std over the 3 seeds.
--as_depth (with --paper) evaluates stage A FlashSAC runs in the depth env with the scan inputs dropped and
zero depth weights (the init arm at 0 stage B steps), to show what stage B adds.
"""
import argparse
import glob
import json
import math
import os
import re
import zlib
from types import SimpleNamespace
from collections import defaultdict

import numpy as np
import torch

from odorsim.odorspaces_method import FRAME, MOVE, OSNet, OSPolicy, GridEnv
from odorsim.depth_env import DepthEnv, GridDepthEnv
from odorsim.rl.flashsac import Actor
from odorsim.rl.flashsac_depth import DepthActorPolicy, DepthEncoder, init_from_stage_a
from odorsim.rl.ppo import ActorCritic
from odorsim.rl.ppo_depth import DepthActorCritic
from odorsim.rl.teacher_student import StudentPolicy, priv_features
from odorsim.tasks import DEFAULT, TASKS, env_kwargs
from odorsim.vec_env import SPLITS, EnvConfig, VecOdorEnv

BINS = [(1.5, 3.0), (3.0, 5.0), (5.0, 7.0), (7.0, 9.01)]
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")  # paper episodes: TASKS[task]["episodes"]


def load_policy(run, dev, stochastic=False, policy_file="policy.pt", as_depth=False):
    """Returns (sensor, make): make(num_envs) gives a fresh (possibly stateful) obs -> action function.
    sensor is "odorspaces[_depth]", "<sensor>" (stage A) or "<sensor>+depth" (stage B)."""
    sensor, pol = _load_policy(run, dev, stochastic, policy_file, as_depth)
    if sensor.startswith("odorspaces") or isinstance(pol, PrivTeacherPolicy):
        return sensor, pol
    return sensor, lambda n: pol


def _load_policy(run, dev, stochastic=False, policy_file="policy.pt", as_depth=False):
    sd = torch.load(os.path.join(run, policy_file), map_location=dev, weights_only=False)
    p = sd["policy"]
    if p["algo"] == "odorspaces":  # sampled actions, as in the original evaluation
        depth = p.get("depth", "rays")
        net = OSNet(depth=depth, gas_dim=p.get("gas_dim", 200)).to(dev)
        net.load_state_dict(p["net"])
        net.eval()
        return "odorspaces_depth" if depth == "cnn" else "odorspaces", lambda n: OSPolicy(net, n, dev, sample=True)
    if p["algo"] == "flashsac_depth":
        cfg = json.load(open(os.path.join(run, "config.json")))["algo"]
        return sd["sensor"] + "+depth", DepthActorPolicy(p, cfg, sd["act_dim"], dev, stochastic)
    if p["algo"] == "world_dir":  # Section 12: direction world model + actor / edit policy (gas + depth only)
        from odorsim.rl.world_dir import WorldDirPolicy
        cfg = json.load(open(os.path.join(run, "config.json")))["algo"]
        return sd["sensor"] + "+depth", WorldDirPolicy(p, cfg, sd["act_dim"], dev)
    if p["algo"] == "local_dir":  # Section 12: local next-step direction model + edit policy (gas + depth only)
        from odorsim.rl.local_dir import LocalDirPolicy
        cfg = json.load(open(os.path.join(run, "config.json")))["algo"]
        return sd["sensor"] + "+depth", LocalDirPolicy(p, cfg, sd["act_dim"], dev)
    if p["algo"] == "ts_student":  # DAgger / RMA / A-RMA students (odorsim/rl/teacher_student.py): gas + depth only
        cfg = json.load(open(os.path.join(run, "config.json")))["algo"]
        return sd["sensor"] + "+depth", StudentPolicy(p, cfg, sd["act_dim"], dev, stochastic)
    if p["algo"] == "ts_teacher":  # diagnostic only: reads its privileged input from the env (bound in paper_main)
        args = json.load(open(os.path.join(run, "config.json")))
        return sd["sensor"] + "+depth", PrivTeacherPolicy(p, args["algo"], sd["act_dim"], dev, args["args"]["priv"])
    if p["algo"] == "ppo_depth":
        ac = DepthActorCritic(p["vec_dim"], p["img_shape"], sd["priv_dim"], sd["act_dim"], feat_dim=p["feat_dim"]).to(dev)
        ac.load_state_dict(p["ac"])
        ac.eval()
        if stochastic:
            return sd["sensor"] + "+depth", lambda o: ac.dist(o).sample().clamp(-1, 1)
        return sd["sensor"] + "+depth", lambda o: ac.dist(o).mean.clamp(-1, 1)
    if p["algo"] == "flashsac" and as_depth:
        return stage_a_as_depth(run, sd, dev, stochastic)
    if p["algo"] == "flashsac":
        cfg = json.load(open(os.path.join(run, "config.json")))["algo"]
        net = Actor(sd["obs_dim"], cfg["actor_hidden"], sd["act_dim"], cfg["actor_blocks"]).to(dev)
        net.load_state_dict(p["actor"])
        net.eval()
        if stochastic:
            def pol(o):
                mean, std = net.mean_std(o, training=False)
                return torch.tanh(mean + std * torch.randn_like(mean))
            return sd["sensor"], pol
        return sd["sensor"], lambda o: torch.tanh(net.mean_std(o, training=False)[0])
    ac = ActorCritic(sd["obs_dim"], sd["priv_dim"], sd["act_dim"]).to(dev)
    ac.load_state_dict(p["ac"])
    if stochastic:
        return sd["sensor"], lambda o: ac.dist(o).sample().clamp(-1, 1)
    return sd["sensor"], lambda o: ac.dist(o).mean.clamp(-1, 1)


class PrivTeacherPolicy:
    """A privileged teacher (train_depth.py --arm pteacher) as a policy factory; bind(env) before use. Its observation
    is not gas + depth only, so scripts/paper_table.py refuses its eval_paper.json (observation "ts_teacher")."""

    def __init__(self, p, cfg, act_dim, dev, priv):
        from odorsim.rl.teacher_student import Teacher
        self.t, self.priv, self.env = Teacher(p, cfg, act_dim, dev), priv, None

    def bind(self, env):
        self.env = env

    def __call__(self, n):
        def pol(obs):
            env, t = self.env, self.t
            e = priv_features(env, self.priv)
            vec = obs[:, :t.vec_dim]
            img = (obs[:, t.vec_dim:] * 255.0).round().to(torch.uint8).view(-1, *t.img_shape)
            return t.label(vec, img, e)[0]
        return pol


def stage_a_as_depth(run, sd, dev, stochastic, res=64, feat_dim=64):
    """A stage A FlashSAC actor as a depth policy: scan input columns dropped, depth-feature columns zero (the
    same conversion as the init arm, flashsac_depth.init_from_stage_a); the depth encoder is unused."""
    c = json.load(open(os.path.join(run, "config.json")))
    e, cfg = c["env"], c["algo"]
    assert sd["sensor"] != "array", "the depth env layout is for the single-inlet sensors"
    token_dim = 1 * e["substeps"] + 4
    scan_lo = e["hist_len"] * token_dim + 3 * e["crop"] * e["crop"]
    obs_dim = sd["obs_dim"]
    vec_dim = obs_dim - e["num_rays"]
    torch.manual_seed(0)
    ns = SimpleNamespace(vec_dim=vec_dim, feat_dim=feat_dim,
                         actor=Actor(vec_dim + feat_dim, cfg["actor_hidden"], sd["act_dim"], cfg["actor_blocks"]).to(dev))
    init_from_stage_a(ns, {"actor": sd["policy"]["actor"]}, scan_lo, scan_lo + e["num_rays"], obs_dim, actor_only=True)
    p = {"actor": ns.actor.state_dict(), "enc": DepthEncoder(res, feat_dim).state_dict(), "vec_dim": vec_dim,
         "img_shape": (res, res), "feat_dim": feat_dim}
    return sd["sensor"] + "+depth", DepthActorPolicy(p, cfg, sd["act_dim"], dev, stochastic)


def episode_set(env, slots, eps, seed):
    """Fixed spawn indices and yaws for each loaded slot (by its (scene, cand) key)."""
    lo, hi = env.spawn_range
    latest = env.pool.t_end - env.cfg.max_steps * env.cfg.dt - env.cfg.dt
    sl, sp, yw, st, keep = [], [], [], [], []
    for p in slots:
        scene, c = env.slot_key[p]
        mask = env._spawn_mask(torch.tensor([p], device=env.device), lo, hi, latest)[0].cpu().numpy()
        valid = np.flatnonzero(mask)
        r = np.random.default_rng(seed * 100003 + zlib.crc32(f"{scene}/{c}".encode()))
        ok = len(valid) > 0
        idx = r.choice(valid, eps, replace=len(valid) < eps) if ok else np.zeros(eps, int)
        sl += [p] * eps
        sp += idx.tolist()
        yw += (r.uniform(0, 2 * np.pi, eps)).tolist()
        w0, w1 = env.cfg.start_window
        st += (r.uniform(w0, min(w1, latest), eps)).tolist()
        keep += [ok] * eps
    t = lambda x, dt: torch.tensor(x, dtype=dt, device=env.device)
    t0 = t(st, torch.float32) if env.cfg.start_mode == "random" else None
    return t(sl, torch.long), t(sp, torch.long), t(yw, torch.float32), t0, np.array(keep)


@torch.no_grad()
def run_episodes(env, policy, **reset_kw):
    N = env.N
    env.reset(torch.arange(N, device=env.device), **reset_kw)
    obs = env._observe()
    finished = torch.zeros(N, dtype=torch.bool, device=env.device)
    out = {k: torch.zeros(N, device=env.device) for k in ("success", "spl", "final_geo", "geo0", "length", "collisions",
                                                          "declares", "max_gas", "time")}
    if isinstance(env, GridEnv):
        horizon = int(np.ceil(env.pool.t_end / ((env.wait + MOVE) * FRAME))) + 2  # until the recording ends
    elif env.cfg.run_to_end:
        horizon = int(np.ceil(env.pool.t_end / env.cfg.dt)) + 1
    else:
        horizon = env.cfg.max_steps
    for _ in range(horizon):
        obs, _, done, info = env.step(policy(obs))
        if info:
            idx = done.nonzero()[:, 0]
            new = ~finished[idx]
            for k in out:
                out[k][idx[new]] = info[k].float()[new]
            finished[idx] = True
        if finished.all():
            break
    return {k: v.cpu().numpy() for k, v in out.items()}


DETECT_FEAT = float(np.log1p(1.0) / 4)  # gas feature of 100 ppm


def failure_modes(ep):
    """Shares of all episodes that failed because: gas never sensed above 100 ppm; sensed but ended no
    closer than 0.5 m to the start distance; ended within 1 m of the source; anything else."""
    fail = ep["success"] < 0.5
    blind = fail & (ep["max_gas"] < DETECT_FEAT)
    near = fail & ~blind & (ep["final_geo"] <= 1.0)
    stuck = fail & ~blind & ~near & (ep["final_geo"] >= ep["geo0"] - 0.5)
    other = fail & ~blind & ~near & ~stuck
    return {f"fail_{k}": float(v.mean()) for k, v in (("blind", blind), ("stuck", stuck), ("near", near), ("other", other))}


def paper_summary(ep, seed_of, n_total):
    """Per test seed SPL %, success % and final distance (m), then mean +- sample std over the seeds."""
    seed_of = np.array(seed_of)
    per = {sd: {"spl": 100 * float(ep["spl"][seed_of == sd].mean()), "success": 100 * float(ep["success"][seed_of == sd].mean()),
                "final_dist": float(ep["final_geo"][seed_of == sd].mean()), "n": int((seed_of == sd).sum())}
           for sd in sorted(set(seed_of))}
    out = {"paper_per_seed": per, "paper_episodes_skipped": int(n_total - len(seed_of))}
    for k in ("spl", "success", "final_dist"):
        v = [x[k] for x in per.values()]
        out[f"paper_{k}_mean"], out[f"paper_{k}_std"] = float(np.mean(v)), float(np.std(v, ddof=1))  # sample std, as the paper
    return out


def summarize(ep, keys):
    s = {k: float(np.mean(ep[k])) for k in ("success", "spl", "final_geo", "length", "collisions", "declares", "time")}
    s["success_200s"] = float(np.mean((ep["success"] > 0.5) & (ep["time"] <= 200.0 + 1e-3)))
    s["episodes"] = int(len(ep["success"]))
    s.update(failure_modes(ep))
    for lo, hi in BINS:
        m = (ep["geo0"] >= lo) & (ep["geo0"] < hi)
        s[f"success_{lo:g}-{hi:g}m"] = float(ep["success"][m].mean()) if m.any() else None
    per = defaultdict(list)
    for i, sc in enumerate(keys):
        per[sc].append(i)
    s["per_scene"] = {sc: {"success": float(ep["success"][ix].mean()), "spl": float(ep["spl"][ix].mean()), "n": len(ix),
                           **failure_modes({k: v[ix] for k, v in ep.items()})}
                      for sc, ix in per.items()}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="test", help="train / val / test, or pool: the sources each run had loaded "
                                                      "at the end of training (memorization check)")
    ap.add_argument("--time_stride", type=int, default=1)
    ap.add_argument("--cands_per_scene", type=int, default=10)
    ap.add_argument("--eps", type=int, default=20)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stochastic", action="store_true", help="sample actions (as in training) instead of the mean")
    ap.add_argument("--run_to_end", action="store_true", help="(non-paper splits) episodes run until the recording ends "
                                                              "instead of the training length (max_steps)")
    ap.add_argument("--policy", default="policy.pt", help="policy file in each run dir, e.g. a snapshot snap_3.pt")
    ap.add_argument("--paper", action="store_true", help="OdorSpaces main-table protocol (see the module docstring)")
    ap.add_argument("--as_depth", action="store_true", help="with --paper: stage A runs in the depth env, scan dropped")
    ap.add_argument("--diag", default=None,
                    help="diagnostics (diag_main): episode set test | train_seen | train_heldout | val_big")
    ap.add_argument("--depth_mode", default="normal", choices=list(DEPTH_MODES), help="with --diag")
    ap.add_argument("--all_snapshots", action="store_true", help="with --diag: every snapshot, not the val-selected one")
    ap.add_argument("--only", nargs="*", default=None, help="with --all_snapshots: just these files (e.g. snap_8.pt)")
    ap.add_argument("--arm_fixed", action="store_true", help="with --paper, arm_active runs: ablation, the arm stays "
                                                             "ahead (arm action 0), written to eval_paper_armfixed")
    ap.add_argument("--declare_gate", default=None, help="with --diag: oracle | ema<T>x<k> (gate_wrap); with --paper: "
                                                         "ema<T>x<k> only (gas only), written to eval_paper_gate-<spec>")
    a = ap.parse_args()
    dev = torch.device("cuda")
    if a.diag:
        return diag_main(a, dev)
    if a.paper:
        return paper_main(a, dev)
    tag = a.split + ("_stoch" if a.stochastic else "") + (f"_ts{a.time_stride}" if a.time_stride != 1 else "") + ("_end" if a.run_to_end else "")
    if a.policy != "policy.pt":
        tag += "_" + os.path.splitext(a.policy)[0]
    policies = defaultdict(list)
    for r in a.runs:
        if not os.path.exists(os.path.join(r, a.policy)):
            print(f"{r}: no {a.policy}, skipped", flush=True)
            continue
        sensor, pol = load_policy(r, dev, a.stochastic, a.policy)
        c = json.load(open(os.path.join(r, "config.json"))).get("env", {})
        group = (sensor, run_task(r), c.get("start_mode", "threshold"), c.get("declare_ends", False),
                 r if a.split == "pool" else "", obs_kwargs(r))
        policies[group].append((r, pol))
    for (sensor, task, mode, declare_ends, own, okw), group in policies.items():
        base = "array" if sensor.startswith("odorspaces") else sensor.replace("+depth", "")
        cfg = EnvConfig(**env_kwargs(task), sensor=base, num_envs=a.chunk * a.eps, num_slots=a.chunk, start_mode=mode,
                        time_stride=a.time_stride, declare_ends=declare_ends, run_to_end=a.run_to_end,
                        **dict(okw))  # the rule each run was trained with
        Env = {"odorspaces": GridEnv, "odorspaces_depth": GridDepthEnv}.get(
            sensor, DepthEnv if sensor.endswith("+depth") else VecOdorEnv)
        env = Env(cfg, SPLITS["train" if a.split == "pool" else a.split], dev, seed=a.seed)
        env.spawn_range = (1.5, 9.0)
        keys = []
        if a.split == "pool":
            pk = torch.load(os.path.join(own, a.policy), map_location="cpu", weights_only=False).get("pool_keys")
            if not pk:
                print(f"{own}: no pool_keys saved, skipped", flush=True)
                continue
            keys = sorted(set(map(tuple, pk)))
        for i, s in enumerate([] if a.split == "pool" else SPLITS[a.split]):
            n = len(env.assets[s].cand_ids)
            r = np.random.default_rng(a.seed + i)
            keys += [(s, int(c)) for c in r.choice(n, min(n, a.cands_per_scene), replace=False)]
        results = {run: defaultdict(list) for run, _ in group}
        scene_of = []
        for start in range(0, len(keys), a.chunk):
            chunk = keys[start:start + a.chunk]
            env.load_slots(chunk)
            slots, spawn, yaw, t0, keep = episode_set(env, range(len(chunk)), a.eps, a.seed)
            n = len(chunk) * a.eps
            if n < env.N:  # pad the last chunk by cycling its episodes (dropped below)
                pad = env.N - n
                rep = torch.arange(pad, device=env.device) % n
                slots = torch.cat([slots, slots[rep]])
                spawn = torch.cat([spawn, spawn[rep]])
                yaw = torch.cat([yaw, yaw[rep]])
                t0 = None if t0 is None else torch.cat([t0, t0[rep]])
                keep = np.concatenate([keep, np.zeros(pad, bool)])
            keep[n:] = False
            scene_of += [env.slot_key[p][0] for p, k in zip(slots.cpu().numpy(), keep) if k]
            for run, make in group:
                torch.manual_seed(a.seed + start)
                ep = run_episodes(env, make(env.N), slots=slots, spawn_idx=spawn, yaw=yaw, t0=t0)
                for k, v in ep.items():
                    results[run][k].append(v[keep])
            print(f"[{sensor}] chunk {start // a.chunk + 1}/{(len(keys) + a.chunk - 1) // a.chunk} done", flush=True)
        for run, res in results.items():
            ep = {k: np.concatenate(v) for k, v in res.items()}
            summ = summarize(ep, scene_of)
            summ.update(split=a.split, stochastic=a.stochastic, sensor=sensor, start_mode=mode, declare_ends=declare_ends,
                        cands_per_scene=a.cands_per_scene, eps_per_cand=a.eps)
            json.dump(summ, open(os.path.join(run, f"eval_{tag}.json"), "w"), indent=1)
            np.savez(os.path.join(run, f"eval_{tag}.npz"), scene=np.array(scene_of), **ep)
            print(run, json.dumps({k: v for k, v in summ.items() if k != "per_scene"}), flush=True)
        if hasattr(env, "close"):
            env.close()


# ----------------------------------------------------------------------------- paper protocol
PAPER_CHUNK = 20  # episodes (= gas slots) per env batch


def obs_kwargs(run):
    """Observation options a run was trained with (its config.json "env"; E2's coarse gas map, Section 10 memories),
    as a hashable key for building its evaluation env."""
    e = json.load(open(os.path.join(run, "config.json"))).get("env", {})
    kw = tuple((k, e[k]) for k in ("coarse_crop", "coarse_res") if k in e and e.get("coarse_crop"))
    kw += tuple((k, True) for k in ("mem_traces", "mem_map") if e.get(k))
    if e.get("arm_radius", 0.5) != 0.5:  # Section 13 ablations
        kw += (("arm_radius", e["arm_radius"]),)
    if e.get("lock_dims"):
        kw += (("lock_dims", tuple(e["lock_dims"])),)
    return kw


def run_task(run):
    """The task a run was trained on (runs from before odorsim/tasks.py: propane)."""
    c = json.load(open(os.path.join(run, "config.json")))
    return c.get("env", {}).get("task") or c.get("args", {}).get("task") or DEFAULT


def snapshot_files(run):
    """snap_1.pt ... snap_n.pt in order (the paper's checkpoints for val selection)."""
    snaps = glob.glob(os.path.join(run, "snap_*.pt"))
    num = lambda f: int(re.fullmatch(r"snap_(\d+)\.pt", os.path.basename(f)).group(1))
    return [os.path.basename(f) for f in sorted((f for f in snaps if re.fullmatch(r"snap_\d+\.pt", os.path.basename(f))), key=num)]


def run_paper_split(env, items, eps):
    """items: [(name, make)]; eps: episode dicts of a data/paper_episodes*.json. Returns {name: per-episode arrays}."""
    grid = isinstance(env, GridEnv)
    res = {name: defaultdict(list) for name, _ in items}
    for start in range(0, len(eps), PAPER_CHUNK):
        chunk = eps[start:start + PAPER_CHUNK]
        n = len(chunk)
        env.load_slots([(e["scene"], env.assets[e["scene"]].cand_ids.index(e["cand"])) for e in chunk])
        idx = torch.arange(env.N, device=env.device) % n  # pad by cycling (dropped below)
        t = lambda key, dt=torch.float32: torch.tensor([chunk[i][key] for i in idx.tolist()], dtype=dt, device=env.device)
        kw = dict(slots=idx, yaw=t("yaw_k") * (math.pi / 2), t0=t("t0"))
        if grid:
            kw["node"] = t("node", torch.long)
        else:
            kw["xz"] = torch.tensor([chunk[i]["xz"] for i in idx.tolist()], dtype=torch.float32, device=env.device)
        for j, (name, make) in enumerate(items):
            torch.manual_seed(start * 1000 + j)
            ep = run_episodes(env, make(env.N), **kw)
            for k, v in ep.items():
                res[name][k].append(v[:n])
    return {name: {k: np.concatenate(v) for k, v in r.items()} for name, r in res.items()}


def arm_fixed_wrap(make):
    """Ablation for arm_active: the arm angle action is held at 0 (inlet straight ahead at arm_radius)."""
    def wrapped(n):
        pol = make(n)

        def act(obs):
            a = pol(obs).clone()
            a[:, 3] = 0.0
            return a
        return act
    return wrapped


def paper_main(a, dev):
    if a.declare_gate is not None:
        assert a.declare_gate.startswith("ema"), "the paper protocol allows gas-only gates (ema<T>x<k>), not the oracle"
    suffix = (f"_gate-{a.declare_gate}" if a.declare_gate else "") + ("_armfixed" if a.arm_fixed else "")
    groups = defaultdict(list)
    for r in a.runs:
        snaps = snapshot_files(r)
        if not snaps:
            print(f"{r}: no snapshots snap_*.pt, skipped", flush=True)
            continue
        makes = {}
        for f in snaps:
            sensor, makes[f] = load_policy(r, dev, False, f, as_depth=a.as_depth)
        groups[(sensor, run_task(r), obs_kwargs(r))].append((r, makes))
    for (sensor, task, okw), group in groups.items():
        episodes = os.path.join(DATA, TASKS[task]["episodes"])
        seeds = json.load(open(episodes))["seeds"]
        order = sorted(seeds)
        base = "array" if sensor.startswith("odorspaces") else sensor.replace("+depth", "")
        cfg = EnvConfig(**env_kwargs(task), sensor=base, num_envs=PAPER_CHUNK, num_slots=PAPER_CHUNK,
                        start_mode="threshold", run_to_end=True, declare_ends=True, **dict(okw))
        Env = {"odorspaces": GridEnv, "odorspaces_depth": GridDepthEnv}.get(
            sensor, DepthEnv if sensor.endswith("+depth") else VecOdorEnv)
        env = Env(cfg, SPLITS["val"] + SPLITS["test"], dev, seed=0)
        for _, makes in group:
            for m in makes.values():
                if hasattr(m, "bind"):
                    m.bind(env)
            assert a.declare_gate is None or not any(isinstance(m, PrivTeacherPolicy) for m in makes.values())
            for f in makes:  # the gate is part of the method: it applies to val selection and test alike
                makes[f] = gate_wrap(makes[f], env, a.declare_gate)
                if a.arm_fixed:
                    assert sensor.startswith("arm_active"), "--arm_fixed is for arm_active runs"
                    makes[f] = arm_fixed_wrap(makes[f])
        # 1) every snapshot on every seed's val episodes
        val = {sd: run_paper_split(env, [((r, f), m) for r, makes in group for f, m in makes.items()], seeds[sd]["val"])
               for sd in order}
        print(f"[{sensor}] val done", flush=True)
        # 2) per run and seed, the best val SPL (ties: the later snapshot) on that seed's test episodes
        chosen = {}
        for r, makes in group:
            for sd in order:
                spl = [(100 * float(val[sd][(r, f)]["spl"].mean()), i, f) for i, f in enumerate(makes)]
                chosen[(r, sd)] = max(spl)[2]
        test = {sd: run_paper_split(env, [(r, makes[chosen[(r, sd)]]) for r, makes in group], seeds[sd]["test"])
                for sd in order}
        print(f"[{sensor}] test done", flush=True)
        for r, makes in group:
            ep = {k: np.concatenate([test[sd][r][k] for sd in order]) for k in test[order[0]][r]}
            seed_of = sum([[sd] * len(seeds[sd]["test"]) for sd in order], [])
            scene_of = [e["scene"] for sd in order for e in seeds[sd]["test"]]
            summ = summarize(ep, scene_of)
            summ.update(paper_summary(ep, seed_of, len(seed_of)))
            summ["selection"] = {sd: {"snapshot": chosen[(r, sd)],
                                      "val_spl": 100 * float(val[sd][(r, chosen[(r, sd)])]["spl"].mean()),
                                      "val_success": 100 * float(val[sd][(r, chosen[(r, sd)])]["success"].mean())}
                                 for sd in order}
            summ["val_by_snapshot"] = {f: {sd: {"spl": 100 * float(val[sd][(r, f)]["spl"].mean()),
                                                "success": 100 * float(val[sd][(r, f)]["success"].mean())} for sd in order}
                                       for f in makes}
            obs_kind = "ts_teacher" if any(isinstance(m, PrivTeacherPolicy) for m in makes.values()) else sensor
            summ["protocol"] = dict(task=task, episodes=os.path.basename(episodes), declare_ends=True, run_to_end=True,
                                    success_radius=cfg.success_radius, checkpoint_selection="val SPL",
                                    snapshots=len(makes), observation=obs_kind, stochastic=sensor.startswith("odorspaces"),
                                    as_depth=a.as_depth, declare_gate=a.declare_gate)
            json.dump(summ, open(os.path.join(r, f"eval_paper{suffix}.json"), "w"), indent=1)
            np.savez(os.path.join(r, f"eval_paper{suffix}.npz"), scene=np.array(scene_of), seed=np.array(seed_of), **ep)
            print(r, json.dumps({k: v for k, v in summ.items() if k not in ("per_scene", "val_by_snapshot")}), flush=True)
        if hasattr(env, "close"):
            env.close()


# ----------------------------------------------------------------------------- generalization diagnostics
# Internal diagnostics only (results/README, generalization diagnostics): they change the evaluation scenes or the
# depth input, so they never feed a paper-protocol table. Same rules, start times and spawn construction as --paper.
DEPTH_MODES = {"normal": "the rendered depth", "const": "a fixed depth image (the batch mean at the first step)",
               "shuffle": "the current depth frame of another episode in the batch"}


def depth_wrap(make, vec_dim, mode):
    if mode == "normal":
        return make

    def wrapped(n):
        pol, fixed = make(n), {}

        def f(obs):
            obs = obs.clone()
            img = obs[:, vec_dim:]
            if mode == "const":
                if "img" not in fixed:
                    fixed["img"] = img.mean(0, keepdim=True)
                obs[:, vec_dim:] = fixed["img"]
            else:
                obs[:, vec_dim:] = img.roll(1, 0)
            return pol(obs)
        return f
    return wrapped


def gate_wrap(make, env, spec):
    """--declare_gate: the policy's declaration (last action > 0) only goes through when the gate allows it, else the
    agent keeps searching. "oracle": within the success radius (privileged, an upper bound for fixing declarations);
    "ema<T>x<k>": the current inlet reading (ppm, mean over substeps) is at least (1 + k) x its exponential moving
    average with time constant T steps, i.e. above the episode's recent background (gas only)."""
    if spec is None:
        return make
    m = re.fullmatch(r"ema(\d+)x([\d.]+)", spec)
    assert spec == "oracle" or m, spec

    def wrapped(n):
        pol, st = make(n), {}

        def f(obs):
            a = pol(obs).clone()
            if spec == "oracle":
                ok = env.geodesic(env.slot, env.pos) <= env.cfg.success_radius
            else:
                T, k = float(m.group(1)), float(m.group(2))
                r = 100.0 * torch.expm1(4.0 * env.readings[:, :env.SV].mean((1, 2)))
                ema = st.get("ema", r)
                ema = torch.where(env.steps == 0, r, ema)
                ok = r >= (1.0 + k) * ema
                st["ema"] = ema + (r - ema) / T
            a[:, -1] = torch.where(ok, a[:, -1], torch.full_like(a[:, -1], -1.0))
            return a
        return f
    return wrapped


def diag_main(a, dev):
    """--diag SET: every run's val-selected snapshot per eval seed (from its eval_paper.json; --all_snapshots: every
    snapshot) on that seed's episodes of SET: test (data/paper_episodes*.json) or train_seen / train_heldout
    (data/diag_episodes_<task>.json, scripts/build_diag_episodes.py), with --depth_mode. Writes
    eval_diag_<SET>_<mode>[_all].json / .npz."""
    tag = (f"{a.diag}_{a.depth_mode}" + ("_stoch" if a.stochastic else "") + ("_all" if a.all_snapshots else "")
           + (f"_gate-{a.declare_gate}" if a.declare_gate else ""))
    groups = defaultdict(list)
    for r in a.runs:
        sel_f = os.path.join(r, "eval_paper.json")
        if not a.all_snapshots and not os.path.exists(sel_f):
            print(f"{r}: no eval_paper.json (val selection), skipped", flush=True)
            continue
        snaps = snapshot_files(r)
        if a.all_snapshots:  # + weight-averaged snapshots (scripts/avg_snapshots.py, E0)
            snaps += sorted(os.path.basename(f) for f in glob.glob(os.path.join(r, "avg_*.pt")))
            if a.only:
                snaps = [f for f in snaps if f in a.only]
        makes = {}
        for f in snaps:
            sensor, makes[f] = load_policy(r, dev, a.stochastic, f)
        sel = None if a.all_snapshots else {sd: v["snapshot"] for sd, v in json.load(open(sel_f))["selection"].items()}
        groups[(sensor, run_task(r), obs_kwargs(r))].append((r, makes, sel))
    for (sensor, task, okw), group in groups.items():
        f = TASKS[task]["episodes"] if a.diag == "test" else f"diag_episodes_{task}.json"
        seeds = json.load(open(os.path.join(DATA, f)))["seeds"]
        order = sorted(seeds)
        base = "array" if sensor.startswith("odorspaces") else sensor.replace("+depth", "")
        cfg = EnvConfig(**env_kwargs(task), sensor=base, num_envs=PAPER_CHUNK, num_slots=PAPER_CHUNK,
                        start_mode="threshold", run_to_end=True, declare_ends=True, **dict(okw))
        Env = {"odorspaces": GridEnv, "odorspaces_depth": GridDepthEnv}.get(
            sensor, DepthEnv if sensor.endswith("+depth") else VecOdorEnv)
        scenes = {"test": SPLITS["val"] + SPLITS["test"], "val_big": SPLITS["val"]}.get(a.diag, SPLITS["train"])
        env = Env(cfg, scenes, dev, seed=0)
        vec_dim = getattr(env, "vec_dim", None)
        assert a.depth_mode == "normal" or vec_dim is not None, "--depth_mode needs a depth env"
        for _, makes, _ in group:
            for m in makes.values():
                if hasattr(m, "bind"):
                    m.bind(env)
        for r, makes, sel in group:
            out = {"protocol": dict(task=task, set=a.diag, episodes=f, depth_mode=a.depth_mode, rules="as --paper",
                                    actions="sampled" if a.stochastic else "tanh(mean)",
                                    declare_gate=a.declare_gate,
                                    selection="all snapshots" if sel is None else "eval_paper.json val selection")}
            todo = list(makes) if sel is None else [None]
            per_snap = {}
            for snap in todo:
                eps, seed_of = defaultdict(list), []
                for sd in order:
                    fsn = snap if snap is not None else sel[sd]
                    res = run_paper_split(env, [(r, gate_wrap(depth_wrap(makes[fsn], vec_dim, a.depth_mode), env,
                                                                a.declare_gate))], seeds[sd][a.diag])[r]
                    for k, v in res.items():
                        eps[k].append(v)
                    seed_of += [sd] * len(seeds[sd][a.diag])
                ep = {k: np.concatenate(v) for k, v in eps.items()}
                scene_of = [e["scene"] for sd in order for e in seeds[sd][a.diag]]
                summ = summarize(ep, scene_of)
                summ.update(paper_summary(ep, seed_of, len(seed_of)))
                if snap is None:
                    out.update(summ)
                    np.savez(os.path.join(r, f"eval_diag_{tag}.npz"), scene=np.array(scene_of), seed=np.array(seed_of), **ep)
                else:
                    per_snap[snap] = {k: summ[k] for k in ("paper_success_mean", "paper_spl_mean", "fail_stuck")}
            if per_snap:
                out["by_snapshot"] = per_snap
            json.dump(out, open(os.path.join(r, f"eval_diag_{tag}.json"), "w"), indent=1)
            print(r, tag, json.dumps({k: v for k, v in out.items() if k.startswith("paper_") or k == "by_snapshot"}),
                  flush=True)
        if hasattr(env, "close"):
            env.close()


if __name__ == "__main__":
    main()
