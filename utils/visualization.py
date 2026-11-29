from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

AGENT_COLORS = {
    "ppo": (255, 180, 0),
    "biomimetic": (0, 200, 255),
    "chemotactic": (0, 255, 100),
    "temporal_gradient": (180, 0, 255),
    "random_walk": (120, 120, 120),
}
DEFAULT_COLOR = (200, 200, 200)

CANVAS_SIZE = 1200
TRAJECTORY_LINE_WIDTH = 6
GAS_OVERLAY_ALPHA = 0.90
TARGET_MARKER_COLOR = (0, 255, 80)
ZERO_EPS = 1e-7
LOG_EPS = 1e-6
GAS_TO_PPM = {"CO2": 546589, "PROPANE": 545522}

_NEIGHBOR_OFFSETS = np.array(
    [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]],
    dtype=np.int64,
)


@dataclass
class TopDownProjection:
    height: int
    width: int
    x_min: float
    x_max: float
    z_min: float
    z_max: float


def reset_episode_visualization_state(env: Any, candidate_index: int) -> None:
    if not env.eval:
        return

    env._topdown_projection = None
    env.agent_trajectory = [np.asarray(env.agent_position, dtype=np.float32).copy()]
    env._trajectory_episode_key = (str(env.scene_name_for_path), str(candidate_index))


def record_agent_trajectory(env: Any) -> None:
    if not env.eval:
        return

    current_key = (str(env.scene_name_for_path), str(env.episode_name))
    if env._trajectory_episode_key != current_key:
        raise RuntimeError(
            f"Trajectory episode mismatch: expected={env._trajectory_episode_key}, current={current_key}"
        )

    env.agent_trajectory.append(np.asarray(env.agent_position, dtype=np.float32).copy())


def populate_visualization_info(env: Any, info: dict) -> dict:
    if env.eval and env.eval_get_gas_map:
        info["gas_map"] = get_top_down_gas_map_max(env, timestep=env.last_sensing_timestep)
    else:
        info["gas_map"] = None

    if not (env.eval and env.will_finish):
        return info

    trajectory_world = _to_float32_lists(env.agent_trajectory)
    oracle_world = _to_float32_lists(env.oracle_trajectories)
    oracle_pixel_xy = _world_points_to_pixel_xy(env, oracle_world)

    info["oracle_trajectory_pixel_xy"] = oracle_pixel_xy
    info["agent_trajectory_pixel_xy"] = _world_points_to_pixel_xy(env, trajectory_world)

    target_row, target_col = world_to_pixel(env, float(env.target_position[0]), float(env.target_position[2]))
    info["target_pixel_xy"] = [float(target_col), float(target_row)]

    if env.eval_get_gas_map:
        background_timestep = int(env.time_limit) // 3
        info["trajectory_background_info"] = {
            "gas_map": get_top_down_gas_map_max(env, timestep=background_timestep),
            "last_scene_name": env.scene_name_for_path,
            "timestep": background_timestep,
            "oracle_trajectory_pixel_xy": oracle_pixel_xy,
        }

    return info


def _to_float32_lists(positions) -> list:
    return [np.asarray(position, dtype=np.float32).tolist() for position in positions]


def _world_points_to_pixel_xy(env: Any, positions: list) -> list:
    pixel_xy = []
    for position in positions:
        p = np.asarray(position, dtype=np.float32)
        row, col = world_to_pixel(env, float(p[0]), float(p[2]))
        pixel_xy.append([float(col), float(row)])
    return pixel_xy


def init_topdown_projection(env: Any, canvas_size: int = CANVAS_SIZE) -> TopDownProjection:
    x_min, x_max, y_min, y_max, _, _ = map(float, env.fds_mesh_range)

    world_x_min, world_x_max = x_min, x_max
    world_z_min, world_z_max = -y_max, -y_min

    x_range = max(world_x_max - world_x_min, 1e-6)
    z_range = max(world_z_max - world_z_min, 1e-6)
    aspect = z_range / x_range

    if aspect >= 1.0:
        height = int(canvas_size)
        width = max(64, int(round(canvas_size / aspect)))
    else:
        width = int(canvas_size)
        height = max(64, int(round(canvas_size * aspect)))

    env._topdown_projection = TopDownProjection(
        height=height,
        width=width,
        x_min=float(world_x_min),
        x_max=float(world_x_max),
        z_min=float(world_z_min),
        z_max=float(world_z_max),
    )
    return env._topdown_projection


def get_topdown_projection(env: Any) -> TopDownProjection:
    projection = getattr(env, "_topdown_projection", None)
    if projection is None:
        projection = init_topdown_projection(env)
    return projection


def world_to_pixel(env: Any, x, z) -> tuple:
    proj = get_topdown_projection(env)

    col_f = (float(x) - proj.x_min) / max(proj.x_max - proj.x_min, 1e-6) * (proj.width - 1)
    row_f = (proj.z_max - float(z)) / max(proj.z_max - proj.z_min, 1e-6) * (proj.height - 1)

    row = int(np.clip(round(row_f), 0, proj.height - 1))
    col = int(np.clip(round(col_f), 0, proj.width - 1))
    return row, col


def build_agent_y_obst_mask_img(env: Any) -> np.ndarray:
    proj = get_topdown_projection(env)

    nz = env.fds_mesh_count[2]
    _, _, _, _, z_min, z_max = map(float, env.fds_mesh_range)
    dz = (z_max - z_min) / nz
    k_agent = int(np.clip(int(np.floor((float(env.agent_position[1]) - z_min) / dz)), 0, nz - 1))

    obst = np.asarray(env.fds_obst_mask, dtype=bool)
    obst_2d = np.any(obst[:, :, : k_agent + 1], axis=2).T

    return cv2.resize(
        obst_2d.astype(np.uint8),
        (proj.width, proj.height),
        interpolation=cv2.INTER_NEAREST,
    ) > 0


def get_top_down_gas_map_max(env: Any, timestep=None) -> np.ndarray:
    proj = get_topdown_projection(env)

    t = int(env.global_timestep if timestep is None else timestep)
    if not (0 <= t < env.time_limit):
        raise IndexError(f"Invalid FDS timestep: {t}, valid range=[0, {env.time_limit - 1}]")

    gas_3d = np.asarray(env.fds_density_lookup_table[:, :, :, t], dtype=np.float32).copy()
    gas_3d[np.asarray(env.fds_obst_mask, dtype=bool)] = 0.0

    if env.gas_type == "PROPANE":
        _refill_propane_target_cell(env, gas_3d, t)

    gas_2d_img = gas_3d.max(axis=2).T
    gas_2d_img = np.maximum(gas_2d_img, 0.0) * float(GAS_TO_PPM[env.gas_type])

    gas_img = cv2.resize(
        gas_2d_img,
        (proj.width, proj.height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(np.float32)
    gas_img[build_agent_y_obst_mask_img(env)] = 0.0

    if env.gas_type == "PROPANE":
        _restore_propane_target_pixel(env, gas_img, t)

    return _colorize_gas_image(gas_img)


def _log_context(env: Any, t: int) -> tuple:
    return (
        f"scene={env.scene_name_for_path}",
        f"episode={env.episode_name}",
        f"timestep={t}",
    )


def _refill_propane_target_cell(env: Any, gas_3d: np.ndarray, t: int) -> None:
    ti, tj, tk = env.get_fds_indices(env.target_position)
    nx, ny, nz = env.fds_mesh_count
    tag = "[PROPANE TARGET CORRECTION SKIPPED - topdown max]"

    if not (0 <= ti < nx and 0 <= tj < ny and 0 <= tk < nz):
        print(
            tag,
            "target FDS index out of bounds",
            f"target_fds={(ti, tj, tk)}",
            f"mesh_count={env.fds_mesh_count}",
            *_log_context(env, t),
        )
        return

    target_val = float(gas_3d[ti, tj, tk])
    if target_val > ZERO_EPS:
        return

    ci = ti + _NEIGHBOR_OFFSETS[:, 0]
    cj = tj + _NEIGHBOR_OFFSETS[:, 1]
    in_grid = (ci >= 0) & (ci < nx) & (cj >= 0) & (cj < ny)

    if not np.any(in_grid):
        print(tag, "no valid neighbors", f"target_fds={(ti, tj, tk)}", *_log_context(env, t))
        return

    neighbor_vals = gas_3d[ci[in_grid], cj[in_grid], tk].astype(np.float32)
    usable = np.isfinite(neighbor_vals) & (neighbor_vals > ZERO_EPS)

    if not np.any(usable):
        print(
            tag,
            "all valid neighbor gas is zero",
            f"target_fds={(ti, tj, tk)}",
            f"neighbor_vals={neighbor_vals.tolist()}",
            *_log_context(env, t),
        )
        return

    fill_val = float(np.max(neighbor_vals[usable]))
    gas_3d[ti, tj, tk] = fill_val
    print(
        "[PROPANE TARGET CORRECTED - topdown max]",
        f"target_fds={(ti, tj, tk)}",
        f"old={target_val:.6e}",
        f"new={fill_val:.6e}",
        *_log_context(env, t),
    )


def _restore_propane_target_pixel(env: Any, gas_img: np.ndarray, t: int) -> None:
    row, col = world_to_pixel(env, float(env.target_position[0]), float(env.target_position[2]))
    if gas_img[row, col] > ZERO_EPS:
        return

    patch = gas_img[max(0, row - 2): row + 3, max(0, col - 2): col + 3]
    valid_patch = np.isfinite(patch) & (patch > ZERO_EPS)
    if not np.any(valid_patch):
        return

    gas_img[row, col] = float(np.max(patch[valid_patch]))
    print(
        "[PROPANE TARGET PIXEL RESTORED - topdown img]",
        f"target_pixel={(col, row)}",
        f"value={float(gas_img[row, col]):.6e}",
        *_log_context(env, t),
    )


def _colorize_gas_image(gas_img: np.ndarray) -> np.ndarray:
    valid_gas_mask = gas_img > 0.0
    normalized = np.zeros_like(gas_img, dtype=np.uint8)

    if np.any(valid_gas_mask):
        log_vals = np.log10(gas_img[valid_gas_mask].astype(np.float32) + LOG_EPS)
        p_low, p_high = np.percentile(log_vals, [5, 95])
        if p_high <= p_low:
            p_low = float(log_vals.min())
            p_high = float(log_vals.max())

        norm_float = (np.log10(gas_img + LOG_EPS) - p_low) / max(p_high - p_low, LOG_EPS)
        norm_float = np.clip(norm_float, 0.0, 1.0) ** 0.9
        normalized[valid_gas_mask] = (norm_float[valid_gas_mask] * 255.0).astype(np.uint8)

    gas_colored = cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)
    gas_colored[~valid_gas_mask] = 0

    smooth = cv2.GaussianBlur(gas_colored, ksize=(0, 0), sigmaX=1.6, sigmaY=1.6)
    alpha = cv2.GaussianBlur(valid_gas_mask.astype(np.float32), ksize=(0, 0), sigmaX=1.4, sigmaY=1.4)
    alpha = np.clip(alpha, 0.0, 1.0)

    gas_colored = (smooth.astype(np.float32) * alpha[..., None]).astype(np.uint8)
    gas_colored[~valid_gas_mask] = 0
    return gas_colored


def merge_top_down_maps(env: Any, info: dict) -> np.ndarray:
    proj = get_topdown_projection(env)
    H, W = proj.height, proj.width
    canvas = np.zeros((H, W, 3), dtype=np.uint8)

    gas_map = info.get("gas_map")
    if gas_map is not None:
        if gas_map.shape[:2] != (H, W):
            gas_map = cv2.resize(gas_map, (W, H), interpolation=cv2.INTER_NEAREST)
        gas_map = np.ascontiguousarray(gas_map, dtype=np.uint8)
        gas_mask = np.any(gas_map > 0, axis=2)
        canvas[gas_mask] = (
            canvas[gas_mask].astype(np.float32) * (1.0 - GAS_OVERLAY_ALPHA)
            + gas_map[gas_mask].astype(np.float32) * GAS_OVERLAY_ALPHA
        ).astype(np.uint8)

    traj_color = AGENT_COLORS.get(getattr(env, "eval_agent_type", "ppo"), DEFAULT_COLOR)

    trajectory = env.agent_trajectory
    pixels = [world_to_pixel(env, p[0], p[2]) for p in trajectory]
    for idx in range(len(pixels) - 1):
        p0 = np.asarray(trajectory[idx], dtype=np.float32)
        p1 = np.asarray(trajectory[idx + 1], dtype=np.float32)
        world_step = float(np.linalg.norm(p1[[0, 2]] - p0[[0, 2]]))
        assert world_step <= env.forward_distance + 1e-4, (
            f"Invalid trajectory segment. world_step={world_step}, forward_distance={env.forward_distance}"
        )

        (r0, c0), (r1, c1) = pixels[idx], pixels[idx + 1]
        cv2.line(canvas, (c0, r0), (c1, r1), traj_color, TRAJECTORY_LINE_WIDTH, cv2.LINE_AA)

    tgt_r, tgt_c = world_to_pixel(env, env.target_position[0], env.target_position[2])
    cv2.drawMarker(
        canvas,
        (tgt_c, tgt_r),
        color=TARGET_MARKER_COLOR,
        markerType=cv2.MARKER_STAR,
        markerSize=20,
        thickness=2,
        line_type=cv2.LINE_AA,
    )

    agt_r, agt_c = world_to_pixel(env, env.agent_position[0], env.agent_position[2])
    forward = np.asarray(env.idx2orientation[env.agent_rotation], dtype=np.float32)
    draw_navigation_marker(canvas, agt_c, agt_r, forward, traj_color)

    return canvas


def draw_navigation_marker(canvas: np.ndarray, cx: int, cy: int, forward: np.ndarray, color, radius: int = 22) -> None:
    cv2.circle(canvas, (cx, cy), radius + 3, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), radius, color, -1, cv2.LINE_AA)

    img_fwd = np.array([forward[0], -forward[2]], dtype=np.float32)
    norm = float(np.linalg.norm(img_fwd))
    if norm > 1e-6:
        img_fwd /= norm
    img_right = np.array([-img_fwd[1], img_fwd[0]], dtype=np.float32)

    center = np.array([cx, cy], dtype=np.float32)
    tip = center + img_fwd * (radius * 0.80)
    left = center - img_fwd * (radius * 0.35) + img_right * (radius * 0.55)
    right = center - img_fwd * (radius * 0.35) - img_right * (radius * 0.55)

    triangle = np.array(
        [[int(round(p[0])), int(round(p[1]))] for p in (tip, left, right)],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [triangle], (255, 255, 255), cv2.LINE_AA)
