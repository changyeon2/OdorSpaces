import json
import logging
import math
import multiprocessing as mp
import os
import sys
import traceback
from collections import defaultdict

from easydict import EasyDict as edict
from habitat.core.dataset import Dataset
from habitat.core.registry import registry

from utils.seeding import dataset_rng, env_worker_seed, seed_env_worker

LOGGER = logging.getLogger(__name__)


@registry.register_dataset(name="OdorSpaces")
class OdorSpacesDataset(Dataset):
    def __init__(self, config):
        self.seed = int(config.seed)

        with open(config.FDS_CONFIG_PATH, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        if not isinstance(raw_data, list):
            raise ValueError("FDS_CONFIG_PATH must contain a top-level JSON list of scene entries")

        train_scenes = list(config.TRAIN_SCENE_NAMES)
        val_scenes = list(config.VAL_SCENE_NAMES)
        test_scenes = list(config.TEST_SCENE_NAMES)
        scene_to_episodes = self._load_scene_entries(raw_data, train_scenes + val_scenes + test_scenes)

        train_rng = dataset_rng(self.seed)
        sampling_rng = dataset_rng(self.seed)

        self.train_episodes = []
        for scene in train_scenes:
            self.train_episodes.extend(sorted(scene_to_episodes[scene], key=lambda e: e.episode_id))
        train_rng.shuffle(self.train_episodes)

        self.val_episodes = []
        for scene in val_scenes:
            self.val_episodes.extend(_sample(scene_to_episodes[scene], config.VAL_EPISODES_PER_SCENE, sampling_rng))
        self.test_episodes = []
        for scene in test_scenes:
            self.test_episodes.extend(_sample(scene_to_episodes[scene], config.TEST_EPISODES_PER_SCENE, sampling_rng))
        sampling_rng.shuffle(self.val_episodes)
        sampling_rng.shuffle(self.test_episodes)

        LOGGER.info(
            "Dataset ready: seed=%d, train=%d, val=%d, test=%d",
            self.seed, len(self.train_episodes), len(self.val_episodes), len(self.test_episodes),
        )

    def get_split(self, split):
        return {"train": self.train_episodes, "val": self.val_episodes, "test": self.test_episodes}[split]

    @staticmethod
    def _create_episode(scene_name, candidate):
        missing = {"odor_source_position_index", "odor_source_ground_truth_position"}.difference(candidate)
        if missing:
            raise ValueError(f"Candidate in scene {scene_name!r} is missing fields: {sorted(missing)}")

        episode_id = int(candidate["odor_source_position_index"])
        target = candidate["odor_source_ground_truth_position"]
        try:
            target = {axis: float(target[axis]) for axis in ("x", "y", "z")}
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid target position for scene={scene_name!r}, episode_id={episode_id}: {target}") from exc
        if not all(math.isfinite(v) for v in target.values()):
            raise ValueError(f"Non-finite target position for scene={scene_name!r}, episode_id={episode_id}: {target}")

        episode = edict()
        episode.scene_name = scene_name
        episode.episode_id = episode_id
        episode.target_position = target
        return episode

    def _load_scene_entries(self, raw_data, selected_scenes):
        selected = set(selected_scenes)
        scene_to_episodes = defaultdict(list)
        seen_keys = set()

        for entry in raw_data:
            scene = entry.get("scene")
            if scene not in selected:
                continue
            for candidate in entry["candidates"]:
                episode = self._create_episode(scene, candidate)
                key = (scene, episode.episode_id)
                if key in seen_keys:
                    raise ValueError(f"Duplicate candidate for scene={scene!r}, episode_id={episode.episode_id}")
                seen_keys.add(key)
                scene_to_episodes[scene].append(episode)

        missing = sorted(s for s in selected if not scene_to_episodes[s])
        if missing:
            raise ValueError(f"Scenes with no candidates in FDS_CONFIG_PATH: {missing}")
        return scene_to_episodes


def _sample(episodes, num_per_scene, rng):
    ordered = sorted(episodes, key=lambda e: e.episode_id)
    if len(ordered) <= num_per_scene:
        return list(ordered)
    return rng.sample(ordered, num_per_scene)


def _make_env(sim_settings):
    from env import OdorSpacesSim

    return OdorSpacesSim(sim_settings)


def _reset_env(env, episode, use_curriculum_learning, curriculum_distance):
    return env.reset(
        episode.scene_name, episode.episode_id, episode.target_position, use_curriculum_learning, curriculum_distance
    )


def _env_worker(remote, sim_settings, seed):
    import faulthandler

    faulthandler.enable()
    env = None
    try:
        seed_env_worker(seed)
        env = _make_env(sim_settings)
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                remote.send(env.step(data))
            elif cmd == "reset":
                remote.send(_reset_env(env, *data))
            elif cmd == "spaces":
                remote.send((env.get_observation_space(), env.get_action_space()))
            elif cmd == "close":
                break
            else:
                raise RuntimeError(f"Unknown VecEnv worker command: {cmd}")
    except EOFError:
        pass
    except Exception as exc:
        print(f"[VecEnv worker {os.getpid()}] crashed: {exc!r}", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                traceback.print_exc()
        remote.close()


class VecEnv:
    def __init__(self, sim_settings, dataset, num_envs, use_multiprocessing=True, base_seed=None):
        if not dataset:
            raise ValueError("VecEnv requires a non-empty dataset")
        self.dataset = dataset
        self.episode_index = 0
        self.num_envs = int(num_envs)
        self.current_episodes = [None] * self.num_envs
        self._use_multiprocessing = bool(use_multiprocessing)
        self._closed = False

        if not self._use_multiprocessing:
            self.envs = [_make_env(sim_settings) for _ in range(self.num_envs)]
            self.observation_spaces = [env.get_observation_space() for env in self.envs]
            self.action_spaces = [env.get_action_space() for env in self.envs]
            return

        if base_seed is None:
            raise ValueError("base_seed is required when use_multiprocessing=True")
        ctx = mp.get_context("spawn")
        pipes = [ctx.Pipe() for _ in range(self.num_envs)]
        self.remotes = [parent for parent, _ in pipes]
        self.procs = [
            ctx.Process(target=_env_worker, args=(child, sim_settings, env_worker_seed(base_seed, index)), daemon=True)
            for index, (_, child) in enumerate(pipes)
        ]
        for process in self.procs:
            process.start()
        for _, child in pipes:
            child.close()

        try:
            self.remotes[0].send(("spaces", None))
            observation_space, action_space = self.remotes[0].recv()
        except Exception:
            self.close()
            raise
        self.observation_spaces = [observation_space] * self.num_envs
        self.action_spaces = [action_space] * self.num_envs

    def _next_episode(self):
        episode = self.dataset[self.episode_index]
        self.episode_index = (self.episode_index + 1) % len(self.dataset)
        return episode

    def get_current_episodes(self):
        return self.current_episodes

    def reset(self, use_curriculum_learning, curriculum_distance):
        episodes = [self._next_episode() for _ in range(self.num_envs)]
        if not self._use_multiprocessing:
            observations = [
                _reset_env(env, ep, use_curriculum_learning, curriculum_distance) for env, ep in zip(self.envs, episodes)
            ]
        else:
            for remote, ep in zip(self.remotes, episodes):
                remote.send(("reset", (ep, use_curriculum_learning, curriculum_distance)))
            observations = [remote.recv() for remote in self.remotes]
        self.current_episodes = episodes
        return observations

    def step(self, actions, use_curriculum_learning, curriculum_distance):
        if len(actions) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} actions, got {len(actions)}")

        if self._use_multiprocessing:
            for remote, action in zip(self.remotes, actions):
                remote.send(("step", action))

        results = []
        for index in range(self.num_envs):
            if self._use_multiprocessing:
                observation, reward, done, info = self.remotes[index].recv()
            else:
                observation, reward, done, info = self.envs[index].step(actions[index])

            if done:
                next_episode = self._next_episode()
                if self._use_multiprocessing:
                    self.remotes[index].send(("reset", (next_episode, use_curriculum_learning, curriculum_distance)))
                    observation = self.remotes[index].recv()
                else:
                    observation = _reset_env(self.envs[index], next_episode, use_curriculum_learning, curriculum_distance)
                self.current_episodes[index] = next_episode
            results.append((observation, reward, done, info))
        return results

    def close(self):
        if self._closed:
            return
        self._closed = True

        if not self._use_multiprocessing:
            for env in self.envs:
                env.close()
            return

        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except Exception:
                pass
        for process in self.procs:
            process.join(timeout=10)
            if process.is_alive():
                LOGGER.warning("Terminating unresponsive environment process pid=%s", process.pid)
                process.terminate()
                process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
        for remote in self.remotes:
            try:
                remote.close()
            except Exception:
                pass
