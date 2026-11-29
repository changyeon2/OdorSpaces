import glob
import json
import os

import cv2
import numpy as np

from utils import visualization
from utils.io import atomic_json_dump

TRAJECTORY_COLORS_BGR = {
    "ppo": (255, 255, 0),
    "biomimetic": (200, 60, 0),
    "chemotactic": (255, 0, 255),
    "temporal_gradient": (255, 255, 255),
    "random_walk": (140, 140, 140),
}
DEFAULT_TRAJECTORY_COLOR_BGR = (220, 220, 220)

ORACLE_COLOR_BGR = (0, 255, 0)
WHITE = (245, 245, 245)
BLACK = (0, 0, 0)
START_COLOR_BGR = (255, 230, 90)
END_COLOR_BGR = (90, 150, 255)
TARGET_COLOR_BGR = (170, 255, 120)
TARGET_MARKER_RADIUS = 5
AGENT_LINE_WIDTH = 18

_INTERPOLATIONS = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
}


def trajectory_color_bgr(agent_type):
    return TRAJECTORY_COLORS_BGR.get(agent_type, DEFAULT_TRAJECTORY_COLOR_BGR)


def make_initial_video_info(env):
    return [{
        "last_scene_name": env.scene_name_for_path,
        "gas_map": visualization.get_top_down_gas_map_max(env),
    }]


def write_video_frame(env, infos, video_writer, video_tmp_path, episode_id, video_dir, split, repeat_tag, fps=10):
    if len(infos) != 1:
        raise ValueError(f"Evaluation video expects one info record, got {len(infos)}")

    info = infos[0]
    if info.get("gas_map") is None:
        return video_writer, video_tmp_path

    frame = visualization.merge_top_down_maps(env, info)
    frame = np.ascontiguousarray(np.flipud(frame), dtype=np.uint8)

    if video_writer is None:
        scene_name = info["last_scene_name"]
        video_tmp_path = os.path.join(video_dir, f"{split}_{repeat_tag}_{scene_name}_{episode_id}_tmp.mp4")
        height, width = frame.shape[:2]
        video_writer = cv2.VideoWriter(video_tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not video_writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter: {video_tmp_path}")

    video_writer.write(frame)
    return video_writer, video_tmp_path


def finalize_episode_video(video_writer, video_tmp_path, video_dir, split, repeat_idx, info, episode_id, episode_stats):
    if video_writer is None:
        return None, None

    video_writer.release()
    repeat_tag = f"trial_{repeat_idx}" if repeat_idx is not None else "trial_single"
    stop_tag = "stop-success" if episode_stats["stop_success"] > 0 else "stop-failure"
    reach_tag = "ever_reached-success" if episode_stats["ever_reached_success"] > 0 else "ever_reached-failure"
    final_video_path = os.path.join(
        video_dir,
        f"{split}_{repeat_tag}_{info['last_scene_name']}_{episode_id}_{stop_tag}_{reach_tag}.mp4",
    )

    if video_tmp_path is not None and os.path.exists(video_tmp_path):
        os.replace(video_tmp_path, final_video_path)
        print(f"[Video Exported] {final_video_path}")

    return None, None


def cleanup_video_writer(video_writer, video_tmp_path):
    if video_writer is not None:
        try:
            video_writer.release()
        except Exception:
            pass

    if video_tmp_path is not None and os.path.exists(video_tmp_path):
        try:
            os.remove(video_tmp_path)
        except OSError:
            pass


def make_sharp_gas_background_from_info(info, scale=4, prefer_merged=False, interpolation="cubic", merge_top_down_maps=None):
    cv_interpolation = _INTERPOLATIONS.get(interpolation, cv2.INTER_CUBIC)

    if prefer_merged:
        if merge_top_down_maps is None:
            raise ValueError("merge_top_down_maps must be provided when prefer_merged=True")
        background = _to_uint8_bgr(merge_top_down_maps(info))
        if scale != 1:
            background = cv2.resize(background, None, fx=scale, fy=scale, interpolation=cv_interpolation)
        return background

    gas_map = info.get("gas_map")
    if gas_map is None:
        return None

    gas_map = np.asarray(gas_map, dtype=np.float32)
    if scale != 1:
        gas_map = cv2.resize(gas_map, None, fx=scale, fy=scale, interpolation=cv_interpolation)
        gas_map = np.maximum(gas_map, 0.0)

    background = _to_uint8_bgr(gas_map)
    gas_valid_mask = np.any(background > 0, axis=2)
    white_background = np.full_like(background, 255, dtype=np.uint8)
    white_background[gas_valid_mask] = background[gas_valid_mask]
    return white_background


def _to_uint8_bgr(img):
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Unsupported image shape for gas map: {img.shape}")
    if img.dtype != np.uint8:
        arr = img.astype(np.float32)
        if arr.max() <= 1.0:
            arr = arr * 255.0
        img = np.clip(arr, 0, 255).astype(np.uint8)
    return img.copy()


def _flip_vertical(image):
    return np.ascontiguousarray(np.flipud(image))


def _scale_points(points, scale):
    if points is None or len(points) == 0:
        return None
    pts = np.asarray(points, dtype=np.float32)
    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]
    if len(pts) == 0:
        return None
    return np.round(pts * scale).astype(np.int32), finite


def draw_oracle_path(canvas, points, color, scale, line_width, alpha):
    scaled = _scale_points(points, scale)
    if scaled is None or len(scaled[0]) < 2:
        return canvas

    poly = scaled[0].reshape(-1, 1, 2)
    overlay = canvas.copy()
    cv2.polylines(overlay, [poly], isClosed=False, color=BLACK, thickness=line_width + 6, lineType=cv2.LINE_AA)
    cv2.polylines(overlay, [poly], isClosed=False, color=color, thickness=line_width, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, dst=canvas)
    return canvas


def draw_trajectory(canvas, points, color, scale, line_width=AGENT_LINE_WIDTH, draw_endpoints=False, collision_flags=None):
    scaled = _scale_points(points, scale)
    if scaled is None:
        return canvas
    pts_scaled, finite = scaled

    if len(pts_scaled) >= 2:
        poly = pts_scaled.reshape(-1, 1, 2)
        cv2.polylines(canvas, [poly], isClosed=False, color=BLACK, thickness=line_width + 6, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [poly], isClosed=False, color=WHITE, thickness=line_width + 3, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [poly], isClosed=False, color=color, thickness=line_width, lineType=cv2.LINE_AA)

    if draw_endpoints:
        radius = max(5, line_width)
        for (x, y), fill in ((pts_scaled[0], START_COLOR_BGR), (pts_scaled[-1], END_COLOR_BGR)):
            center = (int(x), int(y))
            cv2.circle(canvas, center, radius + 3, BLACK, -1, cv2.LINE_AA)
            cv2.circle(canvas, center, radius + 1, WHITE, -1, cv2.LINE_AA)
            cv2.circle(canvas, center, radius - 1, fill, -1, cv2.LINE_AA)

    if collision_flags is not None:
        r = max(6, line_width)
        for p, collided in zip(pts_scaled, np.asarray(collision_flags)[finite]):
            if not collided:
                continue
            x, y = int(p[0]), int(p[1])
            for line_color, thickness in ((BLACK, 4), (color, 2)):
                cv2.line(canvas, (x - r, y - r), (x + r, y + r), line_color, thickness, cv2.LINE_AA)
                cv2.line(canvas, (x - r, y + r), (x + r, y - r), line_color, thickness, cv2.LINE_AA)

    return canvas


def draw_target_marker(canvas, target_xy, scale=1):
    if target_xy is None:
        return canvas

    alpha = (255,) if canvas.shape[2] == 4 else ()
    center = (int(round(float(target_xy[0]) * scale)), int(round(float(target_xy[1]) * scale)))
    r = TARGET_MARKER_RADIUS
    mint = TARGET_COLOR_BGR + alpha
    cv2.circle(canvas, center, r + 5, BLACK + alpha, -1, cv2.LINE_AA)
    cv2.circle(canvas, center, r + 3, WHITE + alpha, -1, cv2.LINE_AA)
    cv2.circle(canvas, center, r + 1, mint, 2, cv2.LINE_AA)
    cv2.circle(canvas, center, max(1, r // 3), mint, -1, cv2.LINE_AA)
    return canvas


def draw_trajectory_legend(canvas, labels_and_colors, title="Agent trajectories"):
    if not labels_and_colors:
        return canvas

    width = canvas.shape[1]
    row_h, title_h = 30, 40
    pad_h = title_h + row_h * len(labels_and_colors) + 18
    out = np.concatenate([np.full((pad_h, width, 3), WHITE, dtype=np.uint8), canvas], axis=0)

    x0, y0 = 24, 18
    cv2.putText(out, title, (x0, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (30, 30, 30), 1, cv2.LINE_AA)
    for i, (label, color) in enumerate(labels_and_colors):
        y = y0 + 52 + i * row_h
        cv2.line(out, (x0, y - 6), (x0 + 42, y - 6), color, 4, cv2.LINE_AA)
        cv2.circle(out, (x0 + 21, y - 6), 5, color, -1, cv2.LINE_AA)
        cv2.putText(out, label, (x0 + 60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.line(out, (0, pad_h - 1), (width - 1, pad_h - 1), (180, 180, 180), 1, cv2.LINE_AA)
    return out


def draw_oracle_path_transparent(canvas_rgba, points, color_bgr, scale, line_width, alpha):
    scaled = _scale_points(points, scale)
    if scaled is None or len(scaled[0]) < 2:
        return canvas_rgba

    poly = scaled[0].reshape(-1, 1, 2)
    cv2.polylines(canvas_rgba, [poly], isClosed=False, color=tuple(color_bgr) + (alpha,), thickness=line_width, lineType=cv2.LINE_AA)
    return canvas_rgba


def draw_trajectory_transparent(canvas_rgba, points, color_bgr, scale, line_width=AGENT_LINE_WIDTH):
    scaled = _scale_points(points, scale)
    if scaled is None:
        return canvas_rgba
    pts_scaled = scaled[0]

    if len(pts_scaled) >= 2:
        poly = pts_scaled.reshape(-1, 1, 2)
        cv2.polylines(canvas_rgba, [poly], isClosed=False, color=BLACK + (255,), thickness=line_width + 6, lineType=cv2.LINE_AA)
        cv2.polylines(canvas_rgba, [poly], isClosed=False, color=WHITE + (255,), thickness=line_width + 3, lineType=cv2.LINE_AA)
        cv2.polylines(canvas_rgba, [poly], isClosed=False, color=tuple(color_bgr) + (255,), thickness=line_width, lineType=cv2.LINE_AA)

    radius = max(5, line_width)
    for (x, y), fill in ((pts_scaled[0], START_COLOR_BGR), (pts_scaled[-1], END_COLOR_BGR)):
        center = (int(x), int(y))
        cv2.circle(canvas_rgba, center, radius + 3, BLACK + (255,), -1, cv2.LINE_AA)
        cv2.circle(canvas_rgba, center, radius + 1, WHITE + (255,), -1, cv2.LINE_AA)
        cv2.circle(canvas_rgba, center, radius - 1, fill + (255,), -1, cv2.LINE_AA)
    return canvas_rgba


def _to_float_or_raw(value):
    try:
        return float(value)
    except Exception:
        return value


def _load_or_create_background(new_bg, new_meta, episode_dir, agent_type, config_key):
    bg_path = os.path.join(episode_dir, "gas_background.png")
    meta_path = os.path.join(episode_dir, "meta.json")

    if not os.path.exists(bg_path):
        cv2.imwrite(bg_path, new_bg)
        atomic_json_dump(new_meta, meta_path)
        return new_bg

    bg = cv2.imread(bg_path, cv2.IMREAD_COLOR)
    if bg is None:
        raise RuntimeError(f"Failed to read canonical trajectory background: {bg_path}")

    if bg.shape != new_bg.shape:
        print(f"[trajectory background warning] shape mismatch. overwriting canonical background. canonical shape={bg.shape}, current shape={new_bg.shape}, episode_dir={episode_dir}, agent_type={agent_type}, config_key={config_key}")
        if not cv2.imwrite(bg_path, new_bg):
            raise RuntimeError(f"Failed to overwrite background: {bg_path}")
        atomic_json_dump(new_meta, meta_path)
        bg = new_bg

    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            old_t = json.load(f).get("background_timestep", None)
        new_t = new_meta.get("background_timestep", None)
        if old_t != new_t:
            print(f"[trajectory background warning] background_timestep differs. canonical={old_t}, current={new_t}, agent_type={agent_type}, config_key={config_key}, episode_dir={episode_dir}. Using canonical background for this overlay.")

    return bg


def save_episode_trajectory_artifacts(info, episode_id, agent_type, config_key, base_dir, trajectory_points, trajectory_actions=None, trajectory_collisions=None, target_xy=None, episode_stats=None, scale=4, prefer_merged_background=False, merge_top_down_maps=None):
    if base_dir is None or trajectory_points is None or len(trajectory_points) == 0:
        return None

    scene_name = info.get("last_scene_name", None)
    safe_scene_name = str(info.get("last_scene_name", "unknown_scene")).replace("/", "_").replace("\\", "_").replace(" ", "_")
    episode_dir = os.path.join(base_dir, f"scene_{safe_scene_name}__episode_{int(episode_id):04d}")
    agent_dir = os.path.join(episode_dir, agent_type, config_key)
    os.makedirs(agent_dir, exist_ok=True)

    new_bg = make_sharp_gas_background_from_info(
        info,
        scale=scale,
        prefer_merged=prefer_merged_background,
        interpolation="cubic",
        merge_top_down_maps=merge_top_down_maps,
    )
    if new_bg is None:
        return None

    new_meta = {
        "episode_id": int(episode_id),
        "scene_name": scene_name,
        "image_size_hw": [int(new_bg.shape[0]), int(new_bg.shape[1])],
        "scale": int(scale),
        "background": "gas_background.png",
        "agent_type_that_created_background": agent_type,
        "config_key_that_created_background": config_key,
        "prefer_merged_background": bool(prefer_merged_background),
        "background_timestep": info.get("timestep", None),
    }
    bg = _load_or_create_background(new_bg, new_meta, episode_dir, agent_type, config_key)

    metrics = {}
    if episode_stats is not None:
        metrics.update({key: _to_float_or_raw(value) for key, value in episode_stats.items()})

    oracle_pixel_xy = info.get("oracle_trajectory_pixel_xy", [])
    traj_json_path = os.path.join(agent_dir, "trajectory.json")
    atomic_json_dump(
        {
            "episode_id": int(episode_id),
            "scene_name": scene_name,
            "agent_type": agent_type,
            "config_key": config_key,
            "scale": int(scale),
            "points_xy": trajectory_points,
            "actions": trajectory_actions if trajectory_actions is not None else [],
            "collisions": trajectory_collisions if trajectory_collisions is not None else [],
            "target_xy": target_xy,
            "oracle_trajectory_pixel_xy": oracle_pixel_xy,
            "metrics": metrics,
        },
        traj_json_path,
    )

    color = trajectory_color_bgr(agent_type)

    overlay = bg.copy()
    if len(oracle_pixel_xy) > 0:
        draw_oracle_path(overlay, oracle_pixel_xy, ORACLE_COLOR_BGR, scale=scale, line_width=38, alpha=0.32)
    draw_trajectory(overlay, trajectory_points, color, scale=scale, draw_endpoints=True, collision_flags=trajectory_collisions)
    draw_target_marker(overlay, target_xy, scale=scale)
    overlay_path = os.path.join(agent_dir, "trajectory_overlay.png")
    cv2.imwrite(overlay_path, _flip_vertical(overlay))

    transparent = np.zeros((bg.shape[0], bg.shape[1], 4), dtype=np.uint8)
    if len(oracle_pixel_xy) > 0:
        draw_oracle_path_transparent(transparent, oracle_pixel_xy, ORACLE_COLOR_BGR, scale=scale, line_width=38, alpha=120)
    draw_trajectory_transparent(transparent, trajectory_points, color, scale=scale)
    draw_target_marker(transparent, target_xy, scale=scale)
    transparent_path = os.path.join(agent_dir, "trajectory_transparent.png")
    cv2.imwrite(transparent_path, _flip_vertical(transparent))

    print(f"[trajectory] saved: {traj_json_path}")
    print(f"[trajectory] saved: {overlay_path}")
    print(f"[trajectory] saved: {transparent_path}")
    return overlay_path


def discover_trajectory_runs(episode_dir):
    runs = []
    for agent_type in sorted(os.listdir(episode_dir)):
        agent_dir = os.path.join(episode_dir, agent_type)
        if not os.path.isdir(agent_dir):
            continue
        for config_key in sorted(os.listdir(agent_dir)):
            run_dir = os.path.join(agent_dir, config_key)
            if os.path.isdir(run_dir) and os.path.exists(os.path.join(run_dir, "trajectory.json")):
                runs.append((agent_type, config_key))
    return runs


def make_trajectory_comparison_figure(episode_dir, output_name="comparison_overlay.png"):
    bg_path = os.path.join(episode_dir, "gas_background.png")
    if not os.path.exists(bg_path):
        print(f"[trajectory comparison] missing background: {bg_path}")
        return None
    canvas = cv2.imread(bg_path, cv2.IMREAD_COLOR)
    if canvas is None:
        print(f"[trajectory comparison] failed to read background: {bg_path}")
        return None

    labels_and_colors = []
    target_xy_to_draw = None
    target_scale_to_draw = 1
    oracle_drawn = False

    for agent_type, config_key in discover_trajectory_runs(episode_dir):
        with open(os.path.join(episode_dir, agent_type, config_key, "trajectory.json"), "r") as f:
            data = json.load(f)

        points = data.get("points_xy", [])
        scale = int(data.get("scale", 1))
        color = trajectory_color_bgr(agent_type)

        oracle_points = data.get("oracle_trajectory_pixel_xy", [])
        if not oracle_drawn and oracle_points:
            draw_oracle_path(canvas, oracle_points, ORACLE_COLOR_BGR, scale=scale, line_width=42, alpha=0.32)
            oracle_drawn = True

        collisions = data.get("collisions", None)
        if collisions is not None and len(collisions) != len(points):
            collisions = None

        target_xy = data.get("target_xy", None)
        if target_xy is not None and target_xy_to_draw is None:
            target_xy_to_draw = target_xy
            target_scale_to_draw = scale

        draw_trajectory(canvas, points, color, scale=scale, collision_flags=collisions)

        label = f"{agent_type}/{config_key}"
        spl = data.get("metrics", {}).get("spl", None)
        if spl is not None:
            label += f"  SPL={float(spl):.2f}"
        labels_and_colors.append((label, color))

    draw_target_marker(canvas, target_xy_to_draw, scale=target_scale_to_draw)
    canvas = draw_trajectory_legend(_flip_vertical(canvas), labels_and_colors, title="Agent trajectories")

    out_path = os.path.join(episode_dir, output_name)
    cv2.imwrite(out_path, canvas)
    print(f"[trajectory comparison] saved: {out_path}")
    return out_path


def make_all_trajectory_comparison_figures(base_dir, output_name="comparison_overlay.png"):
    outputs = []
    for ep_dir in sorted(glob.glob(os.path.join(base_dir, "scene_*__episode_*"))):
        if not os.path.isdir(ep_dir):
            continue
        out = make_trajectory_comparison_figure(ep_dir, output_name=output_name)
        if out is not None:
            outputs.append(out)
    print(f"[trajectory comparison] generated {len(outputs)} figures.")
    return outputs
