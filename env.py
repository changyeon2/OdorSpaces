import math
import os
import pickle
import random
from collections import deque

import habitat_sim
import magnum as mn
import networkx as nx
import numpy as np
from gym import spaces
from habitat.core.registry import registry
from habitat.core.simulator import Simulator
from habitat_sim.utils.settings import make_cfg

from utils import visualization
from utils.io import atomic_npy_dump
from utils.seeding import peek_python_rng
from utils.zip_index import open_zarr_zip

REWARD_PROFILE_ODORSPACES_SHAPED = "odorspaces_shaped"
REWARD_PROFILE_PLUME_DISCOVERY = "plume_discovery"

ACTION_NAMES = {0: "turn_left", 1: "turn_right", 2: "move_forward", 3: "stop"}

HEADING_TO_ORIENTATION = {
    0: np.array([0, 0, -1]),
    1: np.array([1, 0, 0]),
    2: np.array([0, 0, 1]),
    3: np.array([-1, 0, 0]),
}
ORIENTATION_TO_HEADING = {tuple(v.tolist()): k for k, v in HEADING_TO_ORIENTATION.items()}
HEADING_TO_QUATERNION = {
    0: np.quaternion(1.0, 0.0, 0.0, 0.0),
    1: np.quaternion(np.sqrt(2) / 2, 0.0, -np.sqrt(2) / 2, 0.0),
    2: np.quaternion(0.0, 0.0, 1.0, 0.0),
    3: np.quaternion(np.sqrt(2) / 2, 0.0, np.sqrt(2) / 2, 0.0),
}

# Gas probes around the agent are always ordered like this, whatever order
# GAS_GRID_POSITIONS lists them in.
GAS_GRID_ORDER = ("center", "front", "right", "left", "back")

AGENT_HEIGHT = 1.5
AGENT_RADIUS = 0.2
DEPTH_CAMERA_HEIGHT = 0.5
FDS_CELL_SIZE = 0.2

STOP_SUCCESS_REWARD = 15.0
STOP_TIME_BONUS_SCALE = 5.0
STOP_FAILURE_REWARD = -2.0
CLOSER_REWARD = 0.5
CLOSER_WITH_MORE_GAS_REWARD = 0.4
FARTHER_REWARD = -0.25

PLUME_DETECTION_REWARD = 1.0
PLUME_NO_DETECTION_REWARD = 0.0
PLUME_SOURCE_REWARD = 100.0
PLUME_INVALID_STOP_REWARD = 0.0
PLUME_TIMEOUT_REWARD = -100.0


@registry.register_simulator()
class OdorSpacesSim(Simulator):
    def __init__(self, sim_settings):
        self.sim_settings = sim_settings
        self.reward_profile = sim_settings["REWARD_PROFILE"]
        self.use_habitat_sim = bool(sim_settings["USE_HABITAT_SIM"])

        self.gas_grid_positions = sim_settings["GAS_GRID_POSITIONS"]
        self.gas_grid_cell_size = sim_settings["GAS_GRID_CELL_SIZE"]
        self.vertical_gas_positions = sim_settings["VERTICAL_GAS_POSITIONS"]
        self.num_vertical_gas_values = len(self.vertical_gas_positions)
        self.vertical_offsets = np.asarray([float(d) for _, d in self.vertical_gas_positions], dtype=np.float32)
        self.wait_time = sim_settings["WAIT_TIME"]
        self.move_time = sim_settings["MOVE_TIME"]
        self.use_gps_queue = sim_settings["USE_GPS_QUEUE"]
        self.gps_queue_length = sim_settings["GPS_QUEUE_LENGTH"]
        self.use_depth = sim_settings["USE_DEPTH"]
        self.img_width = sim_settings["width"]
        self.img_height = sim_settings["height"]
        self.forward_distance = sim_settings["FORWARD_DISTANCE"]

        if self.reward_profile == REWARD_PROFILE_ODORSPACES_SHAPED:
            self.use_distance_reward = bool(sim_settings["USE_DISTANCE_REWARD"])
            self.use_stop_reward = bool(sim_settings["USE_STOP_REWARD"])
        else:
            self.use_distance_reward = False
            self.use_stop_reward = False

        self.gas_type = sim_settings["GAS_TYPE"]
        self.use_min_gas_threshold = sim_settings["USE_MIN_GAS_THRESHOLD"]
        self.start_gas_threshold = sim_settings["START_GAS_THRESHOLD"]

        self.idx2action = ACTION_NAMES
        self.idx2orientation = HEADING_TO_ORIENTATION
        self.orientation2idx = ORIENTATION_TO_HEADING
        self.idx2quaternion = HEADING_TO_QUATERNION

        self._observation_space = self._build_observation_space()
        self._action_space = spaces.Discrete(4)

        self.scene_grid_info_cache = {}
        self._zarr_store_cache = {}
        self._min_gas_cache = {}
        self._spawn_candidate_cache = {}

        self.sim = None
        self.sims = self._create_habitat_sims() if self.use_habitat_sim else None

    def _build_observation_space(self):
        obs = {}

        self.gas_info_shape = len(self.gas_grid_positions) * self.num_vertical_gas_values * self.wait_time
        obs["gas_info"] = spaces.Box(
            low=np.zeros(self.gas_info_shape, dtype=np.float32),
            high=np.full(self.gas_info_shape, np.inf, dtype=np.float32),
            dtype=np.float32,
        )
        obs["gas_mask_info"] = spaces.Box(low=0, high=1, shape=(self.gas_info_shape,), dtype=np.float32)

        if self.use_gps_queue:
            size = self.gps_queue_length * 4
            obs["gps_queue_info"] = spaces.Box(
                low=np.full(size, -np.inf, dtype=np.float32),
                high=np.full(size, np.inf, dtype=np.float32),
                dtype=np.float32,
            )

        if self.use_depth:
            obs["visual_info"] = spaces.Box(
                low=0.0, high=np.inf, shape=(self.img_height, self.img_width), dtype=np.float32
            )

        return spaces.Dict(obs)

    def get_observation_space(self):
        return self._observation_space

    def get_action_space(self):
        return self._action_space

    def _agent_config(self, cfg, agent_id):
        sensor_specs = cfg.agents[agent_id].sensor_specifications
        if self.use_depth:
            depth_spec = habitat_sim.CameraSensorSpec()
            depth_spec.uuid = "depth_low"
            depth_spec.sensor_type = habitat_sim.SensorType.DEPTH
            depth_spec.resolution = [self.img_height, self.img_width]
            depth_spec.hfov = 90
            depth_spec.position = mn.Vector3(0.0, DEPTH_CAMERA_HEIGHT, 0.0)
            sensor_specs.append(depth_spec)

        return habitat_sim.agent.AgentConfiguration(
            height=AGENT_HEIGHT,
            radius=AGENT_RADIUS,
            sensor_specifications=sensor_specs,
            body_type="cylinder",
        )

    def _create_habitat_sims(self):
        scene_names = {
            "train": self.sim_settings["TRAIN_SCENE_NAMES"],
            "val": self.sim_settings["VAL_SCENE_NAMES"],
            "test": self.sim_settings["TEST_SCENE_NAMES"],
        }[self.sim_settings["RUN_TYPE"]]

        self.agent_id = self.sim_settings["default_agent"]
        sims = {}
        for scene in scene_names:
            self.sim_settings["scene"] = self.sim_settings["SCENE_CONFIG_FILE_TEMPLATE"].replace(
                "FILL_THIS_SCENE_NAME", scene
            )
            cfg = make_cfg(self.sim_settings)
            cfg.agents[self.agent_id] = self._agent_config(cfg, self.agent_id)
            sims[scene] = habitat_sim.Simulator(cfg)
            print(f"[OdorSpacesSim] Scene loaded: {scene}")
        return sims

    def _sync_habitat_agent(self):
        if self.sim is None:
            return
        agent_state = habitat_sim.AgentState()
        agent_state.position = mn.Vector3(*self.agent_position)
        agent_state.rotation = self.idx2quaternion[self.agent_rotation]
        self.sim.agents[self.agent_id].set_state(agent_state)

    def get_scene_info_dir(self):
        return os.path.join(self.sim_settings["SCENE_INFO_PATH"], self.scene_name_for_path)

    def _load_fds_data(self, candidate_index):
        self.episode_name = candidate_index
        fds_root = self.sim_settings["FDS_EXPORTED_SLICES_FOLDER_PATH"]
        scene = self.scene_name_for_path

        self.fds_mesh_range = np.load(os.path.join(fds_root, f"{scene}_fds_mesh_range.npy"), mmap_mode="r")
        self.fds_density_lookup_table = self._open_fds_candidate(fds_root, scene, candidate_index)
        self.fds_mesh_count = self.fds_density_lookup_table.shape[:3]

        # Obstacle cells of the FDS grid
        obst_mask_path = os.path.join(self.get_scene_info_dir(), "fds_obst_mask.npy")
        if not os.path.exists(obst_mask_path):
            raise FileNotFoundError(f"Precomputed FDS obstacle mask not found: {obst_mask_path}")
        self.fds_obst_mask = np.load(obst_mask_path, mmap_mode="r")

    def _open_fds_candidate(self, fds_root, scene, candidate_index):
        if scene not in self._zarr_store_cache:
            zip_path = os.path.join(fds_root, f"{scene}.zarr.zip")
            if not os.path.isfile(zip_path):
                raise FileNotFoundError(f"No FDS data for scene={scene} in {fds_root} (expected {scene}.zarr.zip)")
            self._zarr_store_cache[scene] = open_zarr_zip(zip_path)
        return self._zarr_store_cache[scene][str(candidate_index)]

    def _load_scene_graph(self):
        scene = self.scene_name_for_path

        if scene not in self.scene_grid_info_cache:
            scene_dir = self.get_scene_info_dir()
            paths = {
                "valid_positions": os.path.join(scene_dir, "valid_positions.npy"),
                "graph": os.path.join(scene_dir, f"graph_{self.forward_distance}.pkl"),
                "pos_to_index": os.path.join(scene_dir, f"pos_to_index_{self.forward_distance}.pkl"),
            }
            for name, path in paths.items():
                if not os.path.exists(path):
                    raise FileNotFoundError(f"{name} file not found: {path}")

            self.valid_positions = np.load(paths["valid_positions"], mmap_mode="r")

            i, j, k = self.get_fds_indices_batch(self.valid_positions)
            inside = (
                (i >= 0) & (i < self.fds_mesh_count[0])
                & (j >= 0) & (j < self.fds_mesh_count[1])
                & (k >= 0) & (k < self.fds_mesh_count[2])
            )
            if not np.all(inside):
                raise RuntimeError(
                    f"{np.count_nonzero(~inside)}/{len(self.valid_positions)} valid_positions of scene {scene} "
                    f"are outside the FDS mesh (mesh_count={self.fds_mesh_count}, "
                    f"mesh_range={np.asarray(self.fds_mesh_range).tolist()})."
                )

            with open(paths["graph"], "rb") as f:
                self.graph = pickle.load(f)
            with open(paths["pos_to_index"], "rb") as f:
                self.pos_to_index = pickle.load(f)

            self.geodesic_distance_cache = self._compute_all_pairs_geodesics()
            self.scene_grid_info_cache[scene] = {
                "valid_positions": self.valid_positions,
                "graph": self.graph,
                "pos_to_index": self.pos_to_index,
                "geodesic_distance_cache": self.geodesic_distance_cache,
            }
            print(f"[OdorSpacesSim] Loaded {len(self.valid_positions)} valid positions for scene {scene}")

        cached = self.scene_grid_info_cache[scene]
        self.valid_positions = cached["valid_positions"]
        self.graph = cached["graph"]
        self.pos_to_index = cached["pos_to_index"]
        self.geodesic_distance_cache = cached["geodesic_distance_cache"]

    def _compute_all_pairs_geodesics(self):
        cache = {}
        for pos_i in self.valid_positions:
            for pos_j in self.valid_positions:
                length_and_path = self.get_geodesic_distance(pos_i, pos_j, use_cache=False)
                cache[(self.lookup_position_index(pos_i), self.lookup_position_index(pos_j))] = length_and_path
        return cache

    def _load_scene_cache(self, cache, filename, expected_meta):
        path = os.path.join(self.get_scene_info_dir(), filename)
        if path not in cache:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Precomputed cache not found: {path}")
            with open(path, "rb") as f:
                data = pickle.load(f)
            if data.get("meta") != expected_meta:
                raise RuntimeError(f"Cache config mismatch: {path}\n  cached={data.get('meta')}\n  expected={expected_meta}")
            cache[path] = data

        entry = cache[path]["data"].get(str(self.episode_name))
        if entry is None:
            raise KeyError(f"Candidate {self.episode_name} is missing from precomputed cache {path}")
        return entry

    def lookup_position_index(self, position):
        key = tuple(int(math.trunc(coord * 10)) for coord in position)
        return self.pos_to_index.get(key, None)

    def get_geodesic_distance(self, start_pos, end_pos, use_cache=True):
        start_idx = self.lookup_position_index(start_pos)
        if start_idx is None:
            raise ValueError(f"start_pos {start_pos} is not a valid position")
        end_idx = self.lookup_position_index(end_pos)
        if end_idx is None:
            raise ValueError(f"end_pos {end_pos} is not a valid position")

        if use_cache and hasattr(self, "geodesic_distance_cache"):
            cached = self.geodesic_distance_cache.get((start_idx, end_idx))
            if cached is not None:
                return cached

        path = nx.shortest_path(self.graph, source=start_idx, target=end_idx, weight="weight")
        path_length = nx.shortest_path_length(self.graph, source=start_idx, target=end_idx, weight="weight")
        return path_length, path

    def _min_gas_threshold_start_time(self, pos):
        vertical = tuple(sorted({(str(n), float(o)) for n, o in self.vertical_gas_positions}, key=lambda x: (x[0], x[1])))
        vertical_tag = "-".join(f"{name}{offset:+.1f}" for name, offset in vertical)
        filename = (
            f"min_gas_threshold_cache_task_{self.sim_settings['TASK']}_gas_{self.gas_type}"
            f"_threshold_{self.start_gas_threshold:g}_wait_{self.wait_time}"
            f"_gridcell_{self.gas_grid_cell_size:g}_vertical_{vertical_tag}_npos_{len(self.valid_positions)}.pkl"
        )
        meta = {
            "version": 1,
            "task": str(self.sim_settings["TASK"]),
            "gas_threshold": float(self.start_gas_threshold),
            "wait_time": int(self.wait_time),
            "gas_grid_cell_size": float(self.gas_grid_cell_size),
            "vertical_gas_positions": vertical,
            "gas_type": str(self.gas_type),
            "num_positions": int(len(self.valid_positions)),
        }
        entry = self._load_scene_cache(self._min_gas_cache, filename, meta)

        if entry["target_idx"] != self.target_pos_index:
            raise RuntimeError(f"Min-gas cache target mismatch: cached={entry['target_idx']}, current={self.target_pos_index}")
        if entry["time_limit"] != self.time_limit:
            raise RuntimeError(f"Min-gas cache FDS length mismatch: cached={entry['time_limit']}, current={self.time_limit}")
        if len(entry["hit_times"]) != len(self.valid_positions):
            raise RuntimeError("Min-gas cache position count mismatch")

        pos_index = self.lookup_position_index(pos)
        if pos_index is None:
            raise ValueError(f"Invalid position: {pos}")
        timestep = int(entry["hit_times"][pos_index])
        if timestep < 0:
            raise ValueError(f"No gas threshold hit for scene={self.scene_name_for_path}, candidate={self.episode_name}, pos_index={pos_index}")
        return timestep

    def _spawn_candidates(self):
        meta = {
            "version": 1,
            "forward_distance": float(self.forward_distance),
            "num_positions": int(len(self.valid_positions)),
            "distance_quantum": 0.5,
        }
        entry = self._load_scene_cache(self._spawn_candidate_cache, "spawn_candidate_cache.pkl", meta)
        if entry["target_idx"] != self.target_pos_index:
            raise RuntimeError(f"Spawn cache target mismatch: cached={entry['target_idx']}, current={self.target_pos_index}")
        return entry

    def spawn_agent(self):
        candidates = self._spawn_candidates()
        scene_min_distance = float(candidates["min_reachable_distance"])
        scene_max_distance = float(candidates["max_reachable_distance"])

        if not self.eval:
            min_distance = max(self.sim_settings["CURRICULUM_DISTANCES"][0], scene_min_distance)
            max_distance = min(self.sim_settings["CURRICULUM_DISTANCES"][-1], scene_max_distance)
            if min_distance > max_distance:
                raise RuntimeError(f"No valid spawn distance range: min={min_distance}, max={max_distance}")

            if self.use_curriculum_learning:
                spawn_dist = float(np.clip(self.curriculum_distance, min_distance, max_distance))
            else:
                spawn_dist = peek_python_rng().randrange(int(min_distance * 2), int(max_distance * 2) + 1) / 2

            distance_key = int(round(spawn_dist * 2.0))
            if not np.isclose(spawn_dist, distance_key / 2.0, atol=1e-6, rtol=0.0):
                raise ValueError(f"spawn_dist must be a multiple of 0.5, got {spawn_dist}")

            candidate_indices = candidates["distance_to_indices"].get(distance_key)
            if candidate_indices is None or len(candidate_indices) == 0:
                raise RuntimeError(
                    f"No spawn candidates for scene={self.scene_name_for_path}, candidate={self.episode_name}, "
                    f"spawn_dist={spawn_dist}"
                )
            selected_idx = int(candidate_indices[np.random.randint(len(candidate_indices))])
            selected_position = np.asarray(self.valid_positions[selected_idx], dtype=np.float32).copy()
            self.spawn_dist = spawn_dist
        else:
            self.spawn_dist = float(self.sim_settings["EVAL_MAX_SPAWN_DISTANCE"])
            if self.spawn_dist > scene_max_distance:
                self.spawn_dist = scene_max_distance
                print(f"Requested spawn distance exceeds max reachable distance. Using {self.spawn_dist} instead.")

            candidate_positions = [
                pos for pos in self.valid_positions
                if np.isclose(self.get_geodesic_distance(pos, self.target_position)[0], self.spawn_dist, atol=1e-6)
            ]
            if not candidate_positions:
                raise RuntimeError(f"No valid spawn positions found at distance {self.spawn_dist} from target.")
            selected_position = random.choice(candidate_positions)

        self.init_agent_position = selected_position
        self.agent_position = selected_position
        self.agent_rotation = random.choice([0, 1, 2, 3])
        self._sync_habitat_agent()

    def reset(self, scene_name, candidate_index, target_position, use_curriculum_learning, curriculum_distance):
        self.eval = self.sim_settings["EVAL"]
        self.eval_get_gas_map = self.sim_settings.get("EVAL_GET_GAS_MAP", False)
        self._plume_rewarded_positions = set()

        self.scene_name_for_path = scene_name
        self.target_position = np.array([target_position["x"], target_position["y"], target_position["z"]])

        self._load_fds_data(candidate_index)
        self._load_scene_graph()
        self.target_pos_index = self.lookup_position_index(self.target_position)
        if self.target_pos_index is None:
            raise RuntimeError(f"Target {self.target_position.tolist()} is not a valid node in scene {scene_name}")

        self.use_curriculum_learning = use_curriculum_learning
        self.curriculum_distance = curriculum_distance
        self.image_obs_cache_path = os.path.join(self.sim_settings["IMAGE_OBS_CACHE_PATH"], scene_name)

        print(f"[OdorSpacesSim] Resetting environment with scene: {scene_name}, candidate_index: {candidate_index}")

        self.did_collide = False
        self.num_collisions = 0
        self.time_to_target = None
        self.will_finish = False
        self.final_distance_to_target = 0

        self.global_timestep = 1
        self.time_limit = self.fds_density_lookup_table.shape[3]

        if self.sims is not None:
            self.sim = self.sims[scene_name]
            self.sim.reset(self.agent_id)
        self.spawn_agent()

        visualization.reset_episode_visualization_state(self, candidate_index)
        if self.eval:
            self.eval_agent_type = self.sim_settings["EVAL_AGENT_TYPE"]
            self.ever_reached_target = False

        if self.use_min_gas_threshold:
            self.global_timestep = self._min_gas_threshold_start_time(self.agent_position)
        self.start_time = self.global_timestep

        observation = {}
        if self.use_depth:
            observation["visual_info"] = self.get_image_info()

        self.last_sensing_timestep = self.global_timestep
        if not self.can_sample_fds_window(self.global_timestep):
            raise RuntimeError(
                f"Invalid initial FDS sensing window: t={self.global_timestep}, "
                f"wait_time={self.wait_time}, time_limit={self.time_limit}"
            )
        observation["gas_info"], observation["gas_mask_info"] = self.get_gas_info()

        if self.use_gps_queue:
            self.gps_queue = deque(maxlen=self.gps_queue_length)
            observation["gps_queue_info"] = self.get_gps_queue_info()

        self.global_timestep += self.wait_time
        self.last_observation = observation
        self._reset_path_metrics()
        return observation

    def _reset_path_metrics(self):
        self.previous_distance_to_target, self.shortest_path = self.get_geodesic_distance(
            self.init_agent_position, self.target_position
        )
        self.cumulative_path_length = 0.0
        if self.eval:
            self.oracle_trajectories = self._oracle_trajectory()

    def _oracle_trajectory(self):
        trajectory = [self.agent_position]
        cur_pos = self.agent_position
        heading = self.agent_rotation

        if not np.isclose(cur_pos, self.graph.nodes[self.shortest_path[0]]["pos"]).all():
            raise ValueError("Agent position does not match start of shortest path.")

        for node, next_node_id in zip(self.shortest_path[:-1], self.shortest_path[1:]):
            cur_node = self.graph.nodes[node]["pos"]
            next_node = self.graph.nodes[next_node_id]["pos"]
            desired = self._direction_between_nodes(cur_node, next_node)
            if desired != heading:
                trajectory.append(cur_pos)
                heading = desired
            cur_pos = cur_pos + self.idx2orientation[heading] * self.forward_distance
            assert np.allclose(cur_pos, next_node), "Position mismatch after move_forward"
            trajectory.append(cur_pos)

        trajectory.append(self.target_position)
        return trajectory

    def _direction_between_nodes(self, from_node, to_node):
        x1, _, z1 = from_node
        x2, _, z2 = to_node
        assert not ((x1 != x2) and (z1 != z2)), "Diagonal movement not allowed in grid graph."
        if np.isclose(x1 - x2, self.forward_distance, atol=1e-3):
            return self.orientation2idx[(-1, 0, 0)]
        if np.isclose(x1 - x2, -self.forward_distance, atol=1e-3):
            return self.orientation2idx[(1, 0, 0)]
        if np.isclose(z1 - z2, self.forward_distance, atol=1e-3):
            return self.orientation2idx[(0, 0, -1)]
        if np.isclose(z1 - z2, -self.forward_distance, atol=1e-3):
            return self.orientation2idx[(0, 0, 1)]
        raise ValueError("Nodes are the same; no direction.")

    def can_sample_fds_window(self, timestep, wait_time=None):
        if wait_time is None:
            wait_time = self.wait_time
        return timestep >= 0 and timestep + wait_time <= self.time_limit

    def get_grid_coordinates_relative_to_init(self, position):
        x, _, z = position
        grid_x = int(round((x - self.init_agent_position[0]) / self.forward_distance))
        grid_z = int(round((z - self.init_agent_position[2]) / self.forward_distance))
        return grid_x, grid_z

    def get_fds_indices(self, position):
        position = np.asarray(position, dtype=np.float32)
        if position.shape != (3,):
            raise ValueError(f"position must have shape (3,), got {position.shape}")
        i, j, k = self.get_fds_indices_batch(position[None, :])
        return int(i[0]), int(j[0]), int(k[0])

    def get_fds_indices_batch(self, positions):
        positions = np.asarray(positions, dtype=np.float32)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError(f"positions must have shape (B, 3), got {positions.shape}")

        x_min, x_max, y_min, y_max, z_min, z_max = map(float, self.fds_mesh_range)
        nx_count, ny_count, nz_count = map(int, self.fds_mesh_count)
        dx = (x_max - x_min) / nx_count
        dy = (y_max - y_min) / ny_count
        dz = (z_max - z_min) / nz_count

        spacing = np.array([dx, dy, dz], dtype=np.float64)
        if np.any(spacing <= 0.0) or not np.allclose(spacing, FDS_CELL_SIZE, atol=1e-3, rtol=0.0):
            raise ValueError(
                f"FDS spacing mismatch: spacing={spacing.tolist()}, expected={FDS_CELL_SIZE}, "
                f"mesh_range={np.asarray(self.fds_mesh_range).tolist()}, mesh_count={(nx_count, ny_count, nz_count)}"
            )

        fds_x = positions[:, 0]
        fds_y = -positions[:, 2]
        fds_z = positions[:, 1]

        i = np.floor((fds_x - x_min) / dx).astype(np.int64)
        j = np.floor((fds_y - y_min) / dy).astype(np.int64)
        k = np.floor((fds_z - z_min) / dz).astype(np.int64)

        i[np.isclose(fds_x, x_max, atol=1e-5, rtol=0.0)] = nx_count - 1
        j[np.isclose(fds_y, y_max, atol=1e-5, rtol=0.0)] = ny_count - 1
        k[np.isclose(fds_z, z_max, atol=1e-5, rtol=0.0)] = nz_count - 1
        return i, j, k

    def _read_fds_cells(self, i, j, k, time, wait_time):
        i0, i1 = int(i.min()), int(i.max()) + 1
        j0, j1 = int(j.min()), int(j.max()) + 1
        k0, k1 = int(k.min()), int(k.max()) + 1
        block = np.asarray(self.fds_density_lookup_table[i0:i1, j0:j1, k0:k1, time:time + wait_time], dtype=np.float32)
        return block[i - i0, j - j0, k - k0, :]

    def _sample_positions(self, positions, time, wait_time, zero_eps=1e-7):
        if not self.can_sample_fds_window(time, wait_time):
            raise IndexError(f"Invalid FDS time window - time={time}, wait_time={wait_time}, time_limit={self.time_limit}")

        positions = np.asarray(positions, dtype=np.float32)
        i, j, k = self.get_fds_indices_batch(positions)
        valid = (
            (i >= 0) & (i < self.fds_mesh_count[0])
            & (j >= 0) & (j < self.fds_mesh_count[1])
            & (k >= 0) & (k < self.fds_mesh_count[2])
        )

        propane_source_fix = self.gas_type == "PROPANE" and time != 0
        if propane_source_fix:
            ti, tj, tk = self.get_fds_indices(self.target_position)

        valid_idx = np.where(valid)[0]
        if valid_idx.size > 0:
            obst_hit = np.asarray(self.fds_obst_mask[i[valid_idx], j[valid_idx], k[valid_idx]], dtype=bool)
            if propane_source_fix:
                obst_hit &= ~((i[valid_idx] == ti) & (j[valid_idx] == tj) & (k[valid_idx] == tk))
            valid[valid_idx] &= ~obst_hit

        num = positions.shape[0]
        gas = np.zeros((num, wait_time), dtype=np.float32)
        mask = np.zeros((num, wait_time), dtype=bool)
        if np.any(valid):
            gas[valid] = self._read_fds_cells(i[valid], j[valid], k[valid], time, wait_time)
            mask[valid] = True

        if propane_source_fix and np.any(valid):
            assert np.min(gas[valid]) >= -zero_eps, (
                f"Negative propane gas value detected: min={float(np.min(gas[valid]))}, "
                f"scene={self.scene_name_for_path}, episode={self.episode_name}, time={time}"
            )
            is_source_cell = valid & (i == ti) & (j == tj) & (k == tk)
            needs_fix = is_source_cell & (np.max(gas, axis=1) <= zero_eps)
            if np.any(needs_fix):
                gas_fix = self._propane_source_neighbor_max(ti, tj, tk, time, wait_time)
                for row in np.where(needs_fix)[0]:
                    gas[row] = gas_fix
                    mask[row] = True

        return gas, mask

    def _propane_source_neighbor_max(self, ti, tj, tk, time, wait_time):
        offsets = np.array([[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]], dtype=np.int64)
        ci = ti + offsets[:, 0]
        cj = tj + offsets[:, 1]
        ck = np.full_like(ci, tk)
        nx_count, ny_count, nz_count = self.fds_mesh_count
        in_bounds = (ci >= 0) & (ci < nx_count) & (cj >= 0) & (cj < ny_count) & (ck >= 0) & (ck < nz_count)
        if not np.any(in_bounds):
            raise RuntimeError(f"No in-bound FDS neighbour cells for propane source correction (scene={self.scene_name_for_path})")

        neighbor_gas = self._read_fds_cells(ci[in_bounds], cj[in_bounds], ck[in_bounds], time, wait_time)
        usable = np.any(np.abs(neighbor_gas) > 1e-7, axis=1)
        if not np.any(usable):
            raise RuntimeError(
                f"Propane source correction failed: all 8 neighbour cells are zero "
                f"(scene={self.scene_name_for_path}, episode={self.episode_name}, time={time})"
            )
        return neighbor_gas[usable].max(axis=0).astype(np.float32)

    def get_gas_density(self, position=None, time=None, wait_time=None):
        position = self.agent_position if position is None else position
        time = self.global_timestep if time is None else time
        wait_time = self.wait_time if wait_time is None else wait_time

        position = np.asarray(position, dtype=np.float32)
        single_input = position.ndim == 1
        positions = position[None, :] if single_input else position

        num, num_heights = positions.shape[0], self.num_vertical_gas_values
        sample_positions = np.repeat(positions, repeats=num_heights, axis=0).astype(np.float32, copy=True)
        sample_positions[:, 1] += np.tile(self.vertical_offsets, num)

        gas, mask = self._sample_positions(sample_positions, time=time, wait_time=wait_time)
        gas = gas.reshape(num, num_heights * wait_time)
        mask = mask.reshape(num, num_heights * wait_time)
        return (gas[0], mask[0]) if single_input else (gas, mask)

    def get_gas_density_grid(self):
        fwd = np.asarray(self.idx2orientation[self.agent_rotation], dtype=np.float32)
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        right /= np.linalg.norm(right)
        direction_vectors = {
            "center": np.zeros(3, dtype=np.float32),
            "front": fwd,
            "right": right,
            "left": -right,
            "back": -fwd,
        }

        agent_position = np.asarray(self.agent_position, dtype=np.float32)
        sample_positions = np.stack(
            [
                agent_position + direction_vectors[name].astype(np.float32) * self.gas_grid_cell_size
                for name in GAS_GRID_ORDER
                if name in self.gas_grid_positions
            ],
            axis=0,
        ).astype(np.float32)

        gas, mask = self.get_gas_density(sample_positions)
        return np.asarray(gas, dtype=np.float32).reshape(-1), np.asarray(mask, dtype=bool).reshape(-1)

    def get_image_info(self):
        agent_pos_idx = self.lookup_position_index(self.agent_position)
        depth_path = os.path.join(self.image_obs_cache_path, f"depth_low_{agent_pos_idx}_{self.agent_rotation}.npy")
        if not os.path.exists(depth_path):
            if self.sim is None:
                raise FileNotFoundError(
                    f"Cached depth image not found: {depth_path}. Run with --habitat_sim on to render missing images."
                )
            depth = self.sim.get_sensor_observations(agent_ids=self.agent_id)["depth_low"]
            atomic_npy_dump(depth, depth_path)
        return np.load(depth_path, mmap_mode="r")

    def get_gas_info(self):
        gas_density, gas_mask = self.get_gas_density_grid()
        self.current_gas_info = gas_density
        return gas_density.astype(np.float32), gas_mask.astype(np.float32)

    def get_gps_queue_info(self):
        x, z = self.get_grid_coordinates_relative_to_init(self.agent_position)
        orient = self.idx2orientation[self.agent_rotation]
        self.gps_queue.append((x, z, float(orient[0]), float(orient[2])))

        gps_queue_info = np.zeros((self.gps_queue_length, 4), dtype=np.float32)
        queue_array = np.asarray(self.gps_queue, dtype=np.float32)
        if len(queue_array) > 0:
            gps_queue_info[-len(queue_array):] = queue_array
        return gps_queue_info.reshape(-1)

    def get_current_observation(self):
        observation = {}
        if self.use_depth:
            observation["visual_info"] = self.get_image_info()
        observation["gas_info"], observation["gas_mask_info"] = self.get_gas_info()
        if self.use_gps_queue:
            observation["gps_queue_info"] = self.get_gps_queue_info()
        return observation

    def _turn(self, action_name):
        if action_name == "turn_left":
            self.agent_rotation = (self.agent_rotation - 1) % 4
        elif action_name == "turn_right":
            self.agent_rotation = (self.agent_rotation + 1) % 4
        else:
            raise ValueError(f"Invalid turn action: {action_name}")

    def _move_forward(self):
        proposed_position = self.agent_position + self.forward_distance * self.idx2orientation[self.agent_rotation]
        prop_idx = self.lookup_position_index(proposed_position)
        if prop_idx is None:
            self.did_collide = True
            self.num_collisions += 1
            return

        cur_idx = self.lookup_position_index(self.agent_position)
        if cur_idx is None:
            raise ValueError("Current agent position not found in valid_positions.")
        if not self.graph.has_edge(cur_idx, prop_idx):
            self.did_collide = True
            self.num_collisions += 1
            return

        self.agent_position = self.valid_positions[prop_idx]
        self.cumulative_path_length += self.forward_distance
        self.did_collide = False

    def _stop(self):
        distance_to_target = self.get_geodesic_distance(self.agent_position, self.target_position)[0]
        self.final_distance_to_target = distance_to_target
        at_target = self.lookup_position_index(self.agent_position) == self.target_pos_index
        elapsed = self.global_timestep - self.start_time
        self.will_finish = True
        self.time_to_target = elapsed if at_target else None

        if at_target:
            self.shortest_path_length = self.get_geodesic_distance(self.init_agent_position, self.target_position)[0]

        if self.reward_profile == REWARD_PROFILE_PLUME_DISCOVERY:
            return bool(at_target), float(PLUME_SOURCE_REWARD if at_target else PLUME_INVALID_STOP_REWARD)

        reward = 0.0
        num_steps = elapsed / (self.wait_time + self.move_time)
        if at_target:
            if self.use_stop_reward:
                available_duration = self.time_limit - self.start_time
                time_bonus = max(0.0, 1.0 - elapsed / max(available_duration, 1))
                reward = STOP_SUCCESS_REWARD + STOP_TIME_BONUS_SCALE * time_bonus
            print(
                f"Episode success at step {num_steps}, cumulative_path_length: {self.cumulative_path_length}, "
                f"shortest_path_length: {self.shortest_path_length}"
            )
            return True, float(reward)

        if self.use_stop_reward:
            reward = STOP_FAILURE_REWARD
        print(f"Episode ended at step {num_steps}, distance to target: {distance_to_target}, reward: {reward}")
        return False, float(reward)

    def compute_corrected_gas_progress(self, prev_position):
        positions = np.stack(
            [np.asarray(self.agent_position, dtype=np.float32), np.asarray(prev_position, dtype=np.float32)], axis=0
        )
        gas, mask = self.get_gas_density(position=positions, time=self.global_timestep, wait_time=self.wait_time)
        common_valid = mask[0] & mask[1]
        if not np.any(common_valid):
            return None
        return float(np.mean(gas[0, common_valid] - gas[1, common_valid]))

    def _shaped_step_reward(self, reward, corrected_gas_progress):
        if self.will_finish or not self.use_distance_reward:
            return float(reward)

        current_distance = self.get_geodesic_distance(self.agent_position, self.target_position)[0]

        distance_delta = self.previous_distance_to_target - current_distance
        if distance_delta > 0:
            reward += CLOSER_REWARD
            if corrected_gas_progress is not None and np.isfinite(corrected_gas_progress) and corrected_gas_progress > 1e-6:
                reward += CLOSER_WITH_MORE_GAS_REWARD
        elif distance_delta < 0:
            reward += FARTHER_REWARD

        self.previous_distance_to_target = current_distance
        return float(reward)

    def _plume_discovery_step_reward(self, observation):
        gas = np.asarray(observation["gas_info"], dtype=np.float32).reshape(-1)
        mask = np.asarray(observation["gas_mask_info"], dtype=bool).reshape(-1)
        detected = bool(np.any(gas[mask] >= float(self.start_gas_threshold))) if np.any(mask) else False
        if not detected:
            return float(PLUME_NO_DETECTION_REWARD)

        position_index = int(self.lookup_position_index(self.agent_position))
        if position_index in self._plume_rewarded_positions:
            return float(PLUME_NO_DETECTION_REWARD)
        self._plume_rewarded_positions.add(position_index)
        return float(PLUME_DETECTION_REWARD)

    def _episode_info(self, is_success):
        info = {}
        if self.will_finish and is_success:
            if self.cumulative_path_length + 1e-3 < self.shortest_path_length:
                raise RuntimeError(
                    f"SPL validation failed: cumulative_path_length={self.cumulative_path_length} "
                    f"< shortest_path_length={self.shortest_path_length} in scene {self.scene_name_for_path}."
                )
            if self.shortest_path_length > 0:
                info["spl"] = self.shortest_path_length / max(self.cumulative_path_length, 1e-6)
            elif np.isclose(self.shortest_path_length, 0.0, atol=1e-6):
                info["spl"] = 1.0
            else:
                raise RuntimeError("Shortest path length must be non-negative.")
        else:
            info["spl"] = 0.0

        if self.eval:
            info["last_scene_name"] = self.scene_name_for_path
            info["spawn_dist"] = self.spawn_dist

        if self.will_finish:
            info["final_distance_to_target"] = self.final_distance_to_target
            info["time_to_target"] = self.time_to_target
            info["num_collisions"] = self.num_collisions
        else:
            info["final_distance_to_target"] = 0.0
            info["time_to_target"] = None
            info["num_collisions"] = 0.0

        return visualization.populate_visualization_info(self, info)

    def _terminal_info(self, is_success):
        info = self._episode_info(is_success)
        info["did_collide"] = False
        if self.eval:
            info["ever_reached_target"] = self.ever_reached_target
        return info

    def step(self, action):
        if self.will_finish:
            return {}, 0.0, True, {"spl": 0.0, "final_distance_to_target": 0.0}

        action_name = self.idx2action[action]
        self.did_collide = False

        if action_name == "stop":
            is_success, reward = self._stop()
            return self.last_observation, reward, True, self._terminal_info(is_success)

        sensing_timestep = self.global_timestep + self.move_time
        if not self.can_sample_fds_window(sensing_timestep):
            self.will_finish = True
            self.final_distance_to_target = self.get_geodesic_distance(self.agent_position, self.target_position)[0]
            self.time_to_target = None
            reward = PLUME_TIMEOUT_REWARD if self.reward_profile == REWARD_PROFILE_PLUME_DISCOVERY else 0.0
            return self.last_observation, float(reward), True, self._terminal_info(False)

        prev_position = np.asarray(self.agent_position, dtype=np.float32).copy()
        if action_name in ("turn_left", "turn_right"):
            self._turn(action_name)
        elif action_name == "move_forward":
            self._move_forward()
        else:
            raise ValueError(f"Invalid action index: {action}")
        collision_happened = self.did_collide
        self._sync_habitat_agent()

        self.global_timestep = sensing_timestep
        self.last_sensing_timestep = self.global_timestep

        corrected_gas_progress = None
        if (
            self.reward_profile == REWARD_PROFILE_ODORSPACES_SHAPED
            and action_name == "move_forward"
            and not collision_happened
            and self.use_distance_reward
        ):
            corrected_gas_progress = self.compute_corrected_gas_progress(prev_position)

        observation = self.get_current_observation()
        if self.reward_profile == REWARD_PROFILE_PLUME_DISCOVERY:
            reward = self._plume_discovery_step_reward(observation)
        else:
            reward = self._shaped_step_reward(0.0, corrected_gas_progress)

        self.global_timestep += self.wait_time
        self.last_observation = observation
        visualization.record_agent_trajectory(self)

        if self.eval and not self.ever_reached_target and self.lookup_position_index(self.agent_position) == self.target_pos_index:
            self.ever_reached_target = True
            print(f"Target reached at physical timestep {self.global_timestep}")

        info = self._episode_info(None)
        info["did_collide"] = collision_happened
        if self.eval:
            info["ever_reached_target"] = self.ever_reached_target
        return observation, reward, False, info

    def close(self):
        if self.sims is not None:
            for sim in self.sims.values():
                sim.close()
            self.sims = None
        self.sim = None
