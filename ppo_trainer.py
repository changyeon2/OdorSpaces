#!/usr/bin/env python3

# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import time
from collections import deque

import numpy as np
import torch
import wandb
from habitat import logger
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from common.rollout_storage import RolloutStorage
from common.utils import batch_obs, linear_decay
from dataset import OdorSpacesDataset, VecEnv
from policy import OdorSpacesPolicy
from ppo import PPO
from rule_based_agents import RuleBasedAgent
from utils import eval_artifacts, evaluation
from utils.io import atomic_torch_save
from utils.paths import run_key, trajectory_comparison_dir

TRAIN_STAT_KEYS = ("count", "reward", "step", "spl", "final_distance_to_target", "success", "time_to_target", "num_collisions")


def select_device(gpu_id):
    if torch.cuda.is_available():
        return torch.device("cuda", gpu_id)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class PPOTrainer:
    def __init__(self, config):
        self.config = config
        self.envs = None
        self.actor_critic = None
        self.agent = None
        self.device = select_device(config.TORCH_GPU_ID)

    def _setup_actor_critic_agent(self, observation_space):
        ppo_cfg = self.config.RL.PPO
        spaces = observation_space.spaces
        self.actor_critic = OdorSpacesPolicy(
            cnn_observation_space=spaces.get("visual_info"),
            gas_info_observation_space=spaces.get("gas_info"),
            gps_queue_observation_space=spaces.get("gps_queue_info"),
            action_space=self.envs.action_spaces[0],
            policy_architecture=self.config.POLICY_ARCHITECTURE,
            use_recurrent_memory=self.config.USE_RECURRENT_MEMORY,
            rnn_hidden_size=ppo_cfg.hidden_size,
        )
        logger.info("policy architecture: %s", self.actor_critic.policy_architecture)
        logger.info("recurrent memory: %s", "enabled" if self.actor_critic.recurrent_memory_enabled else "disabled")
        self.actor_critic.to(self.device)

        self.agent = PPO(
            actor_critic=self.actor_critic,
            clip_param=ppo_cfg.clip_param,
            ppo_epoch=ppo_cfg.ppo_epoch,
            num_mini_batch=ppo_cfg.num_mini_batch,
            value_loss_coef=ppo_cfg.value_loss_coef,
            entropy_coef=ppo_cfg.entropy_coef,
            lr=ppo_cfg.lr,
            eps=ppo_cfg.eps,
            max_grad_norm=ppo_cfg.max_grad_norm,
        )

    def save_checkpoint(self, file_name):
        atomic_torch_save({"state_dict": self.agent.state_dict()}, os.path.join(self.trial_dir, file_name))

    @staticmethod
    def load_checkpoint(checkpoint_path):
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
            raise ValueError(f"Invalid checkpoint format: {checkpoint_path}")
        return checkpoint

    def _advance_curriculum(self, update):
        if self.curriculum_stage >= len(self.curriculum_distances) - 1:
            return
        if (update - self.stage_start_update + 1) < self.max_stage_updates:
            return
        self.curriculum_stage += 1
        self.stage_start_update = update + 1
        print(f"[Curriculum] Advanced to stage {self.curriculum_stage}, spawn_dist={self.curriculum_distances[self.curriculum_stage]:.1f}")

    def _collect_rollout_step(self, rollouts, running, totals):
        pth_time = 0.0
        t_start = time.time()
        with torch.no_grad():
            step_observation = {k: v[rollouts.step] for k, v in rollouts.observations.items()}
            values, actions, actions_log_probs, recurrent_hidden_states, prev_outs_new = self.actor_critic.act(
                step_observation,
                rollouts.recurrent_hidden_states[rollouts.step],
                rollouts.prev_outs[rollouts.step],
                rollouts.prev_actions[rollouts.step],
                rollouts.masks[rollouts.step],
            )
        pth_time += time.time() - t_start

        t_start = time.time()
        outputs = self.envs.step(
            [a[0].item() for a in actions],
            self.config.sim_settings["USE_CURRICULUM_LEARNING"],
            self.curriculum_distances[self.curriculum_stage],
        )
        observations, rewards, dones, infos = [list(x) for x in zip(*outputs)]
        env_time = time.time() - t_start

        t_start = time.time()
        batch = batch_obs(observations)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32).unsqueeze(1)
        masks = torch.as_tensor([[0.0] if done else [1.0] for done in dones], dtype=torch.float32)

        def done_values(fn):
            return torch.as_tensor([[fn(info) if done else 0.0] for done, info in zip(dones, infos)], dtype=torch.float32)

        success = done_values(lambda info: 1.0 if float(info["spl"]) > 0.0 else 0.0)
        finished = 1 - masks
        running["reward"] += rewards_t
        running["step"] += 1
        totals["reward"] += finished * running["reward"]
        totals["spl"] += finished * done_values(lambda info: float(info["spl"]))
        totals["final_distance_to_target"] += finished * done_values(lambda info: float(info["final_distance_to_target"]))
        totals["success"] += finished * success
        totals["time_to_target"] += finished * done_values(
            lambda info: float(info["time_to_target"]) if info["time_to_target"] is not None else 0.0
        )
        totals["num_collisions"] += finished * done_values(lambda info: float(info["num_collisions"]))
        totals["step"] += finished * running["step"]
        totals["count"] += finished
        running["reward"] *= masks
        running["step"] *= masks

        rollouts.insert(batch, recurrent_hidden_states, prev_outs_new, actions, actions_log_probs, values, rewards_t, masks)
        pth_time += time.time() - t_start
        return pth_time, env_time, self.envs.num_envs

    def _update_agent(self, rollouts):
        ppo_cfg = self.config.RL.PPO
        t_start = time.time()
        with torch.no_grad():
            last_observation = {k: v[-1] for k, v in rollouts.observations.items()}
            next_value = self.actor_critic.get_value(
                last_observation,
                rollouts.recurrent_hidden_states[-1],
                rollouts.prev_outs[-1],
                rollouts.prev_actions[-1],
                rollouts.masks[-1],
            ).detach()
        rollouts.compute_returns(next_value, ppo_cfg.use_gae, ppo_cfg.gamma, ppo_cfg.tau)
        value_loss, action_loss, dist_entropy = self.agent.update(rollouts)
        rollouts.after_update()
        return time.time() - t_start, value_loss, action_loss, dist_entropy

    def train(self, trial_dir):
        config = self.config
        ppo_cfg = config.RL.PPO
        self.trial_dir = trial_dir
        with open(os.path.join(trial_dir, "config.yaml"), "w") as f:
            with open(config.CONFIG_PATH, "r") as src:
                f.write(src.read())

        train_episodes = OdorSpacesDataset(config).train_episodes
        if not train_episodes:
            raise RuntimeError("Training dataset is empty.")

        self.curriculum_distances = np.asarray(config.sim_settings["CURRICULUM_DISTANCES"], dtype=np.float32)
        self.curriculum_stage = 0
        self.stage_start_update = 1
        self.max_stage_updates = max(1, config.NUM_UPDATES // len(self.curriculum_distances))

        wandb_started = False
        try:
            self.envs = VecEnv(config.sim_settings, train_episodes, num_envs=config.NUM_PROCESSES, base_seed=config.seed)
            self._setup_actor_critic_agent(self.envs.observation_spaces[0])
            logger.info("agent number of parameters: %s", sum(p.numel() for p in self.agent.parameters()))

            run_name = f"Train_{config.SCENE_DATASET}_{config.TASK}_{config.CONFIG_NAME}_seed_{config.TRAINING_SEED}_{os.path.basename(trial_dir)}"
            wandb.init(project="odorspaces", name=run_name, mode=config.WANDB_MODE, dir=trial_dir)
            wandb_started = True

            if self.actor_critic.net.prev_out_size != self.actor_critic.net.recurrent_state_size:
                raise RuntimeError("RolloutStorage requires prev_out_size == recurrent_state_size.")
            rollouts = RolloutStorage(
                ppo_cfg.num_steps,
                self.envs.num_envs,
                self.envs.observation_spaces[0],
                self.envs.action_spaces[0],
                self.actor_critic.net.recurrent_state_size,
            )
            rollouts.to(self.device)

            observations = self.envs.reset(
                use_curriculum_learning=config.sim_settings["USE_CURRICULUM_LEARNING"],
                curriculum_distance=float(self.curriculum_distances[self.curriculum_stage]),
            )
            batch = batch_obs(observations)
            for sensor in rollouts.observations:
                rollouts.observations[sensor][0].copy_(batch[sensor])
            rollouts.masks[0].zero_()

            shape = (self.envs.num_envs, 1)
            running = {"reward": torch.zeros(shape), "step": torch.zeros(shape)}
            totals = {key: torch.zeros(shape) for key in TRAIN_STAT_KEYS}
            windows = {key: deque(maxlen=ppo_cfg.reward_window_size) for key in TRAIN_STAT_KEYS}

            t_start = time.time()
            env_time = pth_time = 0.0
            count_steps = 0
            count_checkpoints = 1
            lr_scheduler = (
                CosineAnnealingLR(self.agent.optimizer, T_max=config.NUM_UPDATES, eta_min=0.0)
                if ppo_cfg.use_lr_scheduler else None
            )

            for update in range(1, config.NUM_UPDATES + 1):
                if ppo_cfg.use_linear_clip_decay:
                    self.agent.clip_param = ppo_cfg.clip_param * linear_decay(update - 1, config.NUM_UPDATES)

                for _ in tqdm(range(ppo_cfg.num_steps), desc=f"update {update}/{config.NUM_UPDATES}", leave=False):
                    d_pth, d_env, d_steps = self._collect_rollout_step(rollouts, running, totals)
                    pth_time += d_pth
                    env_time += d_env
                    count_steps += d_steps

                current_lr = float(self.agent.optimizer.param_groups[0]["lr"])
                d_pth, value_loss, action_loss, dist_entropy = self._update_agent(rollouts)
                pth_time += d_pth
                if lr_scheduler is not None:
                    lr_scheduler.step()

                for key in TRAIN_STAT_KEYS:
                    windows[key].append(totals[key].clone())
                deltas = {
                    key: (w[-1] - w[0]).sum().item() if len(w) > 1 else w[0].sum().item() for key, w in windows.items()
                }
                count = max(deltas["count"], 1.0)
                log = {
                    "Reward": deltas["reward"] / count,
                    "SPL": deltas["spl"] / count,
                    "Episode_length": deltas["step"] / count,
                    "Final_Distance_to_Target": deltas["final_distance_to_target"] / count,
                    "Success_Rate": deltas["success"] / count * 100.0,
                    "Num_Collisions": deltas["num_collisions"] / count,
                    "Value_Loss": value_loss,
                    "Action_Loss": action_loss,
                    "Entropy": dist_entropy,
                    "Learning_Rate": current_lr,
                    "Curriculum_Distance": float(self.curriculum_distances[self.curriculum_stage]),
                }
                if deltas["success"] > 0:
                    log["Time_to_Target"] = deltas["time_to_target"] / deltas["success"]
                wandb.log(log, step=count_steps)

                if update % config.LOG_INTERVAL == 0:
                    elapsed = max(time.time() - t_start, 1e-9)
                    logger.info("update: %s\tfps: %.3f\t", update, count_steps / elapsed)
                    logger.info("update: %s\tenv-time: %.3fs\tpth-time: %.3fs\tframes: %s", update, env_time, pth_time, count_steps)
                    window_count = (windows["count"][-1] - windows["count"][0]).sum()
                    if window_count > 0:
                        window_reward = (windows["reward"][-1] - windows["reward"][0]).sum()
                        logger.info("Average window size %s reward: %.3f", len(windows["reward"]), (window_reward / window_count).item())
                    else:
                        logger.info("No episodes finish in current window")

                if update % config.CHECKPOINT_INTERVAL == 0:
                    self.save_checkpoint(f"ckpt.{count_checkpoints}.pth")
                    count_checkpoints += 1

                self._advance_curriculum(update)
        finally:
            if wandb_started:
                try:
                    wandb.finish()
                except Exception as exc:
                    logger.warning("Failed to finish wandb cleanly: %s", exc)
            if self.envs is not None:
                try:
                    self.envs.close()
                finally:
                    self.envs = None

    def eval(self, agent_type, split, checkpoint_path, result_path, eval_dir, trial_idx, get_gas_map):
        config = self.config
        config.sim_settings["EVAL"] = True
        config.sim_settings["EVAL_GET_GAS_MAP"] = bool(get_gas_map)
        config.sim_settings["EVAL_AGENT_TYPE"] = agent_type
        config.sim_settings["RUN_TYPE"] = split

        rule_based = None
        if agent_type != "ppo":
            rule_based = RuleBasedAgent(agent_type, config.GAS_STAT, config.seed)
        elif checkpoint_path is None:
            raise ValueError("checkpoint_path must be provided for PPO evaluation.")

        key = run_key(config, agent_type, trial_idx, checkpoint_path)
        video_dir = os.path.join(eval_dir, "videos", key)
        comparison_dir = trajectory_comparison_dir(config, config.seed, split) if get_gas_map else None
        if get_gas_map:
            os.makedirs(video_dir, exist_ok=True)
            os.makedirs(comparison_dir, exist_ok=True)

        eval_episodes = OdorSpacesDataset(config).get_split(split)
        if not eval_episodes:
            raise RuntimeError(f"Evaluation dataset is empty for split={split}.")
        print(f"Number of {split} episodes: {len(eval_episodes)}")

        checkpoint = self.load_checkpoint(checkpoint_path) if agent_type == "ppo" else None
        video_writer = video_tmp_path = None

        try:
            self.envs = VecEnv(config.sim_settings, eval_episodes, num_envs=1, use_multiprocessing=False)
            env = self.envs.envs[0]

            hidden_states = prev_outs = None
            if agent_type == "ppo":
                self._setup_actor_critic_agent(self.envs.observation_spaces[0])
                self.agent.load_state_dict(checkpoint["state_dict"], strict=True)
                self.actor_critic.eval()
                hidden_states = torch.zeros(
                    self.actor_critic.net.num_recurrent_layers, 1, self.actor_critic.net.recurrent_state_size, device=self.device
                )
                prev_outs = torch.zeros(1, self.actor_critic.net.prev_out_size, device=self.device)

            episode_reward = torch.zeros(1, 1, device=self.device)
            prev_actions = torch.zeros(1, 1, device=self.device, dtype=torch.long)
            recurrent_masks = torch.zeros(1, 1, device=self.device)
            stats_by_episode = {}
            episode_steps = 0
            prev_did_collide = False

            observations = self.envs.reset(use_curriculum_learning=False, curriculum_distance=None)
            batch = batch_obs(observations, self.device)
            episode_id = self.envs.get_current_episodes()[0].episode_id
            if get_gas_map:
                video_writer, video_tmp_path = eval_artifacts.write_video_frame(
                    env, eval_artifacts.make_initial_video_info(env), video_writer, video_tmp_path,
                    episode_id, video_dir, split, "run",
                )

            while len(stats_by_episode) < len(eval_episodes):
                if agent_type == "ppo":
                    with torch.no_grad():
                        _, actions, _, hidden_states, prev_outs = self.actor_critic.act(
                            batch, hidden_states, prev_outs, prev_actions, recurrent_masks,
                            deterministic=False,
                        )
                    prev_actions.copy_(actions)
                    action = int(actions[0, 0].item())
                else:
                    action = int(rule_based.act(env, prev_did_collide))

                outputs = self.envs.step([action], use_curriculum_learning=False, curriculum_distance=None)
                observations, rewards, dones, infos = [list(x) for x in zip(*outputs)]
                batch = batch_obs(observations, self.device)
                info, done = infos[0], dones[0]
                episode_steps += 1
                prev_did_collide = bool(info["did_collide"])
                episode_reward += torch.as_tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)

                if not done and get_gas_map:
                    video_writer, video_tmp_path = eval_artifacts.write_video_frame(
                        env, infos, video_writer, video_tmp_path, episode_id, video_dir, split, "run"
                    )

                if done:
                    stats = evaluation.episode_stats(info, episode_reward[0].item(), episode_steps)
                    episode_key = (info["last_scene_name"], episode_id)
                    if episode_key in stats_by_episode:
                        raise RuntimeError(f"Duplicate evaluation episode key: {episode_key}")
                    stats_by_episode[episode_key] = stats

                    video_writer, video_tmp_path = eval_artifacts.finalize_episode_video(
                        video_writer, video_tmp_path, video_dir, split, 0, info, episode_id, stats
                    )
                    if get_gas_map:
                        self._save_trajectory(info, episode_id, agent_type, key, comparison_dir, stats)

                    episode_reward.zero_()
                    episode_steps = 0
                    prev_did_collide = False
                    if rule_based is not None:
                        rule_based.reset()

                    if len(stats_by_episode) < len(eval_episodes):
                        episode_id = self.envs.get_current_episodes()[0].episode_id
                        if get_gas_map:
                            video_writer, video_tmp_path = eval_artifacts.write_video_frame(
                                env, eval_artifacts.make_initial_video_info(env), video_writer, video_tmp_path,
                                episode_id, video_dir, split, "run",
                            )

                recurrent_masks = torch.as_tensor([[0.0] if done else [1.0]], dtype=torch.float32, device=self.device)

            results = evaluation.aggregate(stats_by_episode)
            if comparison_dir is not None:
                eval_artifacts.make_all_trajectory_comparison_figures(comparison_dir, output_name="comparison_overlay.png")
            evaluation.save_result_json(result_path, results, split, agent_type, checkpoint_path, config.seed)
            evaluation.print_results(results, split, agent_type, checkpoint_path)
            return results
        finally:
            eval_artifacts.cleanup_video_writer(video_writer, video_tmp_path)
            if self.envs is not None:
                try:
                    self.envs.close()
                except Exception as exc:
                    print(f"[eval] Warning: failed to close envs cleanly: {exc}")
                finally:
                    self.envs = None

    @staticmethod
    def _save_trajectory(info, episode_id, agent_type, key, comparison_dir, stats):
        background_info = info.get("trajectory_background_info")
        trajectory_points = info.get("agent_trajectory_pixel_xy", [])
        if background_info is None:
            print("[trajectory warning] trajectory_background_info missing in terminal info.")
        elif not trajectory_points:
            print(f"[trajectory warning] empty trajectory for episode_id={episode_id}")
        else:
            eval_artifacts.save_episode_trajectory_artifacts(
                info=background_info,
                episode_id=episode_id,
                agent_type=agent_type,
                config_key=key,
                base_dir=comparison_dir,
                trajectory_points=trajectory_points,
                trajectory_actions=None,
                trajectory_collisions=None,
                target_xy=info.get("target_pixel_xy"),
                episode_stats=stats,
                scale=3,
                prefer_merged_background=False,
            )
