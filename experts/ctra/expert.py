"""CTRA / Hermite interpolation and lane projection for temporary gaps."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from completion.nusc_utils import (
    _local_velocity,
    class_is_vehicle,
    interpolate_z,
    local_to_global,
    make_rotation,
    state_size,
    state_xy,
    state_yaw,
    wrap_angle,
)


def _hermite_local(history: list[dict], future: list[dict], missing: list[dict],
                   origin: Sequence[float]) -> list[tuple[float, float, float]]:
    left, right = history[-1], future[0]
    lx, ly = state_xy(left)
    rx, ry = state_xy(right)
    lyaw, ryaw = state_yaw(left), state_yaw(right)
    lvx, lvy = _local_velocity(left, origin)
    rvx, rvy = _local_velocity(right, origin)
    t0, t1 = int(left["timestamp"]), int(right["timestamp"])
    span = max((t1 - t0) / 1e6, 1e-3)
    out = []
    for m in missing:
        u = min(max((int(m["timestamp"]) - t0) / max(t1 - t0, 1), 0.0), 1.0)
        h00 = 2 * u ** 3 - 3 * u ** 2 + 1
        h10 = u ** 3 - 2 * u ** 2 + u
        h01 = -2 * u ** 3 + 3 * u ** 2
        h11 = u ** 3 - u ** 2
        x = h00 * lx + h10 * span * lvx + h01 * rx + h11 * span * rvx
        y = h00 * ly + h10 * span * lvy + h01 * ry + h11 * span * rvy
        yaw = wrap_angle(lyaw + u * wrap_angle(ryaw - lyaw))
        out.append((x, y, yaw))
    return out


def _lane_points(target: dict) -> list[tuple[float, float]]:
    pts = []
    for lane in target.get("map_polylines", []):
        for p, m in zip(lane.get("points", []), lane.get("mask", [])):
            if m > 0.5:
                pts.append((float(p[0]), float(p[1])))
    return pts


def _project_to_lane(points: list[tuple[float, float, float]],
                     target: dict, cfg: dict) -> list[tuple[float, float, float]]:
    if not class_is_vehicle(target.get("class_name", "")):
        return points
    ctra = cfg.get("ctra", {})
    weight = float(ctra.get("lane_projection_weight", 0.2))
    radius = float(ctra.get("lane_projection_radius", 2.5))
    if weight <= 0:
        return points
    lanes = _lane_points(target)
    if not lanes:
        return points
    out = []
    for x, y, yaw in points:
        best_d, best = 1e9, None
        for lx, ly in lanes:
            d = math.hypot(lx - x, ly - y)
            if d < best_d:
                best_d, best = d, (lx, ly)
        if best is not None and best_d <= radius:
            x = x * (1.0 - weight) + best[0] * weight
            y = y * (1.0 - weight) + best[1] * weight
        out.append((x, y, yaw))
    return out


def temporary_frames(target: dict, cfg: dict) -> list[dict]:
    history = target.get("history", [])
    future = target.get("future", [])
    missing = target.get("missing", [])
    if not history or not future or not missing:
        return []
    origin = target["meta"]["origin"]
    local = _hermite_local(history, future, missing, origin)
    local = _project_to_lane(local, target, cfg)
    left = history[-1]
    right = future[0]
    size = state_size(left)
    conf = float(cfg.get("ctra", {}).get("conf_interpolated", 0.6))
    frames = []
    for (x, y, local_yaw), m in zip(local, missing):
        gx, gy = local_to_global(x, y, origin)
        yaw = wrap_angle(local_yaw + float(origin[2]))
        z = interpolate_z(left, right, int(m["timestamp"]))
        frames.append({
            "gap_id": target["gap_id"],
            "scene_token": target["scene_token"],
            "instance_token": target["instance_token"],
            "class_name": target["class_name"],
            "gap_type": target["gap_type"],
            "sample_token": m["sample_token"],
            "timestamp": int(m["timestamp"]),
            "translation": [float(gx), float(gy), float(z)],
            "size": size,
            "rotation": make_rotation(yaw),
            "yaw": float(yaw),
            "confidence": conf,
            "provenance": "interpolated",
            "expert": "ctra",
        })
    return frames


def terminal_fallback_frames(target: dict, cfg: dict) -> list[dict]:
    """Only used when the LAFormer checkpoint is unavailable."""
    history = target.get("history", [])
    missing = target.get("missing", [])
    if not history or not missing:
        return []
    last = history[-1]
    x, y = float(last["translation"][0]), float(last["translation"][1])
    yaw = float(last["yaw"])
    vx, vy = last.get("velocity", [0.0, 0.0])
    omega = 0.0
    if len(history) >= 2:
        prev = history[-2]
        dt = max((last["timestamp"] - prev["timestamp"]) / 1e6, 1e-3)
        omega = wrap_angle(yaw - float(prev["yaw"])) / dt
        if abs(vx) < 1e-6 and abs(vy) < 1e-6:
            vx = (x - float(prev["translation"][0])) / dt
            vy = (y - float(prev["translation"][1])) / dt
    t0 = int(last["timestamp"])
    size = state_size(last)
    conf = float(cfg.get("ctra", {}).get("conf_extrapolated", 0.4))
    frames = []
    for m in missing:
        dt = max((int(m["timestamp"]) - t0) / 1e6, 0.0)
        gx = x + vx * dt
        gy = y + vy * dt
        gyaw = wrap_angle(yaw + omega * dt)
        frames.append({
            "gap_id": target["gap_id"],
            "scene_token": target["scene_token"],
            "instance_token": target["instance_token"],
            "class_name": target["class_name"],
            "gap_type": target["gap_type"],
            "sample_token": m["sample_token"],
            "timestamp": int(m["timestamp"]),
            "translation": [float(gx), float(gy), float(last["translation"][2])],
            "size": size,
            "rotation": make_rotation(gyaw),
            "yaw": float(gyaw),
            "confidence": conf,
            "provenance": "extrapolated",
            "expert": "ctra-fallback",
        })
    return frames


class CTRAExpert:
    name = "ctra"

    def predict(self, target: dict, cfg: dict) -> list[dict]:
        if target.get("gap_type") == "terminal":
            raise ValueError("terminal gaps are handled by LAFormer")
        return temporary_frames(target, cfg)


def frames_for_target(target: dict, cfg: dict) -> list[dict]:
    return CTRAExpert().predict(target, cfg)
