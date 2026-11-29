from collections import OrderedDict

import numpy as np

from utils.seeding import baseline_rng

TURN_LEFT, TURN_RIGHT, FORWARD, STOP = 0, 1, 2, 3

RULE_BASED_AGENTS = ("biomimetic", "chemotactic", "temporal_gradient", "random_walk")
GAS_GRID_ORDER = ["center", "front", "right", "left", "back"]

LGA_MAX_UNIQUE_SAMPLES = 10


def canonical_agent_type(agent_type):
    if agent_type != "ppo" and agent_type not in RULE_BASED_AGENTS:
        raise ValueError(f"Unknown agent_type {agent_type!r}; expected ppo or one of {RULE_BASED_AGENTS}")
    return agent_type


def directional_gas(env, gas_stat):
    if list(env.gas_grid_positions) != GAS_GRID_ORDER:
        raise ValueError(f"Rule-based agents require GAS_GRID_POSITIONS={GAS_GRID_ORDER}, got {env.gas_grid_positions}")

    gas = np.asarray(env.current_gas_info)
    segment = env.num_vertical_gas_values * env.wait_time
    if gas.size != len(GAS_GRID_ORDER) * segment:
        raise ValueError(f"Unexpected current_gas_info size: {gas.size}")

    values = {}
    for index, name in enumerate(GAS_GRID_ORDER):
        chunk = np.asarray(gas[index * segment:(index + 1) * segment], dtype=np.float64)
        if gas_stat == "max":
            values[name] = float(np.max(chunk))
        elif gas_stat == "mean":
            values[name] = float(np.mean(chunk))
        else:
            raise ValueError(f"Unknown GAS_STAT: {gas_stat}")
    return values


class RuleBasedAgent:
    def __init__(self, agent_type, gas_stat, seed):
        self.agent_type = canonical_agent_type(agent_type)
        self.gas_stat = gas_stat
        self.rng = baseline_rng(seed)
        self.reset()

    def reset(self):
        self._biomimetic_state = None
        self._lga_samples = None

    def act(self, env, did_collide):
        if self.agent_type == "random_walk":
            return self.rng.choice(range(4))
        if self.agent_type == "biomimetic":
            return self._biomimetic(env, did_collide)
        if self.agent_type == "chemotactic":
            return self._chemotactic(env, did_collide)
        return self._temporal_gradient(env, did_collide)

    def _biomimetic(self, env, did_collide):
        if self._biomimetic_state is None:
            self._biomimetic_state = {"mode": "zigzag", "count": 0, "turn_dir": self.rng.choice([0, 1]), "loop_dir": None}
        state = self._biomimetic_state

        if did_collide:
            state.update(mode="zigzag", count=0, loop_dir=None)
            return state["turn_dir"]

        gas = directional_gas(env, self.gas_stat)
        if gas["center"] > max(gas["front"], gas["left"], gas["right"], gas["back"]):
            return STOP

        if gas["front"] > gas["center"]:
            state.update(mode="zigzag", count=0, turn_dir=self.rng.choice([0, 1]), loop_dir=None)
            return FORWARD

        if state["mode"] == "zigzag":
            action = state["turn_dir"]
            state["turn_dir"] = 1 - action
            state["count"] += 1
            if state["count"] >= 3:
                state["mode"] = "loop"
                state["loop_dir"] = 1 - action
            return action

        return state["loop_dir"]

    def _chemotactic(self, env, did_collide):
        if did_collide:
            return self.rng.choice([0, 1])

        gas = directional_gas(env, self.gas_stat)
        if gas["center"] > max(gas["front"], gas["left"], gas["right"], gas["back"]):
            return STOP

        neighbours = {"front": gas["front"], "left": gas["left"], "right": gas["right"], "back": gas["back"]}
        best = max(neighbours, key=neighbours.get)
        if best == "front":
            return FORWARD
        if best == "left":
            return TURN_LEFT
        if best == "right":
            return TURN_RIGHT
        return TURN_LEFT if gas["left"] >= gas["right"] else TURN_RIGHT

    def _temporal_gradient(self, env, did_collide):
        if self._lga_samples is None:
            self._lga_samples = OrderedDict()
            self._lga_prev_action = None
            self._lga_init_timestep = float(env.global_timestep)

        gas = directional_gas(env, self.gas_stat)
        if gas["center"] > max(gas["front"], gas["left"], gas["right"], gas["back"]):
            self._lga_prev_action = STOP
            return STOP

        grid_x, grid_z = env.get_grid_coordinates_relative_to_init(np.array(env.agent_position, copy=True))
        cur_t = (float(env.global_timestep) - self._lga_init_timestep) / float(env.wait_time + env.move_time)
        key = (int(grid_x), int(grid_z))
        self._lga_samples[key] = (float(grid_x), float(grid_z), float(cur_t), float(gas["center"]))
        self._lga_samples.move_to_end(key)
        while len(self._lga_samples) > LGA_MAX_UNIQUE_SAMPLES:
            self._lga_samples.popitem(last=False)

        if did_collide:
            action = self.rng.choice([0, 1])
            self._lga_prev_action = action
            return action

        def explore():
            if self._lga_prev_action is None or self._lga_prev_action in (TURN_LEFT, TURN_RIGHT):
                action = FORWARD
            else:
                action = int(self.rng.choice([0, 1]))
            self._lga_prev_action = action
            return action

        if len(self._lga_samples) < 4:
            return explore()

        hist = np.asarray(list(self._lga_samples.values()), dtype=np.float32)
        X, gs = hist[:, :3], hist[:, 3]
        X_mean, X_std = X.mean(axis=0), X.std(axis=0)
        if np.any(X_std < 1e-8):
            return explore()

        A = np.column_stack([(X - X_mean) / X_std, np.ones(len(hist), dtype=np.float32)])
        coeffs, _, rank, _ = np.linalg.lstsq(A, gs, rcond=None)
        if rank < 4:
            return explore()

        grad_dir = np.asarray([coeffs[0] / X_std[0], coeffs[1] / X_std[1]], dtype=np.float32)
        grad_norm = float(np.linalg.norm(grad_dir))
        if grad_norm <= 1e-8:
            self._lga_prev_action = FORWARD
            return FORWARD
        grad_dir /= grad_norm

        def xz(heading):
            o = env.idx2orientation[heading]
            return np.asarray([o[0], o[2]], dtype=np.float32)

        fwd_idx = env.agent_rotation
        fwd_score = float(np.dot(xz(fwd_idx), grad_dir))
        left_score = float(np.dot(xz((fwd_idx - 1) % 4), grad_dir))
        right_score = float(np.dot(xz((fwd_idx + 1) % 4), grad_dir))
        action = FORWARD if fwd_score >= max(left_score, right_score) else (TURN_LEFT if left_score > right_score else TURN_RIGHT)
        self._lga_prev_action = action
        return action
