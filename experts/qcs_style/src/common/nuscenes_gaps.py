"""nuScenes track / gap utilities for QCStyle.

The gap JSON format is intentionally simple:

{
  "meta": {...},
  "gaps": [
    {
      "gap_id": "scene:instance:left_frame:right_frame",
      "scene_token": "...",
      "instance_token": "...",
      "class_name": "car",
      "gap_type": "pseudo" | "real",
      "history": [state, ...],
      "future": [state, ...],
      "missing": [state, ...],   # GT only for pseudo gaps
      "meta": {...}
    }
  ]
}

All ``translation`` values are global; local coordinates are added under
``local_translation`` / ``local_yaw`` for model training.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils import splits
from pyquaternion import Quaternion

# nuScenes 23 raw categories -> ResWorld / VAD 10 classes.
CLASS_MAP_23_TO_10 = {
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "human.pedestrian.personal_mobility": None,
    "human.pedestrian.stroller": None,
    "human.pedestrian.wheelchair": None,
    "animal": None,
    "movable_object.barrier": "barrier",
    "movable_object.debris": None,
    "movable_object.pushable_pullable": None,
    "movable_object.trafficcone": "traffic_cone",
    "static_object.bicycle_rack": None,
    "vehicle.bicycle": "bicycle",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.car": "car",
    "vehicle.construction": "construction_vehicle",
    "vehicle.emergency.ambulance": None,
    "vehicle.emergency.police": None,
    "vehicle.motorcycle": "motorcycle",
    "vehicle.trailer": "trailer",
    "vehicle.truck": "truck",
}

NEIGHBOR_CLASSES = ["car", "truck", "bus", "trailer", "construction_vehicle",
                    "pedestrian", "motorcycle", "bicycle"]


def get_split_scenes(version: str, split: str) -> List[str]:
    """Return official split scene *names* (e.g. scene-0003)."""
    if version == "v1.0-mini":
        table = {"train": splits.mini_train, "val": splits.mini_val, "all": splits.mini_train + splits.mini_val}
    else:
        table = {"train": splits.train, "val": splits.val, "all": splits.train + splits.val}
    if split not in table:
        raise ValueError(f"Unknown split {split!r}; choose from {sorted(table)}")
    return list(table[split])


def resolve_scene_tokens(nusc: NuScenes, scene_names: Iterable[str]) -> List[str]:
    """Convert official scene names to nuScenes scene tokens.

    ``nusc.get('scene', ...)`` expects a token, while ``splits.*`` contains
    names such as ``scene-0003``.  This was the source of KeyError: 'scene-0003'.
    """
    name_to_token = {s["name"]: s["token"] for s in nusc.scene}
    missing = [n for n in scene_names if n not in name_to_token]
    if missing:
        raise KeyError(f"Unknown scene names: {missing[:5]}")
    return [name_to_token[n] for n in scene_names]


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def quat_to_yaw(q: Sequence[float]) -> float:
    return float(Quaternion(q).yaw_pitch_roll[0])


def yaw_to_quat(yaw: float) -> List[float]:
    return list(Quaternion(axis=[0.0, 0.0, 1.0], angle=float(yaw)))


def local_from_global(x: float, y: float, yaw: float, origin: Sequence[float]) -> Tuple[float, float, float]:
    ox, oy, oyaw = float(origin[0]), float(origin[1]), float(origin[2])
    dx, dy = x - ox, y - oy
    c, s = math.cos(oyaw), math.sin(oyaw)
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    return lx, ly, wrap_angle(yaw - oyaw)


def global_from_local(x: float, y: float, yaw: float, origin: Sequence[float]) -> Tuple[float, float, float]:
    ox, oy, oyaw = float(origin[0]), float(origin[1]), float(origin[2])
    c, s = math.cos(oyaw), math.sin(oyaw)
    gx = c * x - s * y + ox
    gy = s * x + c * y + oy
    return gx, gy, wrap_angle(yaw + oyaw)


def annotation_to_state(nusc: NuScenes, ann: dict, frame_idx: int, sample_token: str, timestamp: int) -> dict:
    instance = nusc.get("instance", ann["instance_token"])
    category = nusc.get("category", instance["category_token"])
    cls = CLASS_MAP_23_TO_10.get(category["name"])
    yaw = quat_to_yaw(ann["rotation"])
    vel = nusc.box_velocity(ann["token"])[:2]
    vel = np.nan_to_num(np.asarray(vel, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "frame_idx": int(frame_idx),
        "sample_token": sample_token,
        "timestamp": int(timestamp),
        "translation": [float(v) for v in ann["translation"]],
        "size": [float(v) for v in ann["size"]],
        "rotation": [float(v) for v in ann["rotation"]],
        "yaw": float(yaw),
        "velocity": [float(vel[0]), float(vel[1])],
        "num_pts": int(ann.get("num_lidar_pts", 0) + ann.get("num_radar_pts", 0)),
        "class_name": cls,
        "raw_category": category["name"],
    }


def scene_samples(nusc: NuScenes, scene_token: str) -> List[dict]:
    scene = nusc.get("scene", scene_token)
    out = []
    cur = scene["first_sample_token"]
    while cur:
        sample = nusc.get("sample", cur)
        out.append(sample)
        cur = sample["next"]
    return out


def build_scene_tracks(nusc: NuScenes, scene_token: str, classes: Sequence[str]) -> Tuple[List[dict], Dict[str, List[dict]]]:
    samples = scene_samples(nusc, scene_token)
    tracks: Dict[str, List[dict]] = defaultdict(list)
    allowed = set(classes)
    for idx, sample in enumerate(samples):
        for ann_token in sample["anns"]:
            ann = nusc.get("sample_annotation", ann_token)
            state = annotation_to_state(nusc, ann, idx, sample["token"], sample["timestamp"])
            if state["class_name"] in allowed:
                tracks[ann["instance_token"]].append(state)
    for token in tracks:
        tracks[token].sort(key=lambda s: s["frame_idx"])
    return samples, tracks


def ego_distance(nusc: NuScenes, sample: dict, box_xy: Sequence[float]) -> float:
    try:
        sd_token = sample["data"]["LIDAR_TOP"]
        sd = nusc.get("sample_data", sd_token)
        ego = nusc.get("ego_pose", sd["ego_pose_token"])
        ex, ey = ego["translation"][:2]
        return float(math.hypot(box_xy[0] - ex, box_xy[1] - ey))
    except Exception:
        return 0.0


def _add_local(state: dict, origin: Sequence[float]) -> dict:
    lx, ly, lyaw = local_from_global(state["translation"][0], state["translation"][1], state["yaw"], origin)
    out = dict(state)
    out["local_translation"] = [float(lx), float(ly), float(state["translation"][2])]
    out["local_yaw"] = float(lyaw)
    return out


def _sample_states(states: List[dict], max_states: int) -> List[dict]:
    """Uniformly subsample a neighbor track so long gaps stay covered."""
    if len(states) <= max_states:
        return states
    idx = np.linspace(0, len(states) - 1, max_states).round().astype(int)
    return [states[i] for i in idx]


def _neighbor_state(state: dict, origin: Sequence[float]) -> dict:
    """Compact neighbor state: local pose plus global velocity."""
    lx, ly, lyaw = local_from_global(
        state["translation"][0], state["translation"][1], state["yaw"], origin)
    vx, vy = state.get("velocity", [0.0, 0.0])
    return {
        "timestamp": int(state["timestamp"]),
        "sample_token": state["sample_token"],
        "local_translation": [float(lx), float(ly), 0.0],
        "local_yaw": float(lyaw),
        "velocity": [float(vx), float(vy)],
        "size": [float(v) for v in state["size"]],
    }


def _collect_neighbors(all_tracks: Dict[str, List[dict]], target_token: str,
                       origin: Sequence[float], start_ts: int, end_ts: int,
                       radius: float = 30.0, max_neighbors: int = 8,
                       max_states: int = 10) -> List[dict]:
    ox, oy = float(origin[0]), float(origin[1])
    candidates = []
    for inst, states in all_tracks.items():
        if inst == target_token:
            continue
        sel = [s for s in states if start_ts - 1_000_000 <= s["timestamp"] <= end_ts + 1_000_000]
        if not sel:
            continue
        min_d = min(math.hypot(s["translation"][0] - ox, s["translation"][1] - oy) for s in sel)
        if min_d > radius:
            continue
        candidates.append((min_d, inst, _sample_states(sel, max_states)))
    candidates.sort(key=lambda x: x[0])
    return [
        {"instance_token": inst, "class_name": sel[0]["class_name"],
         "states": [_neighbor_state(s, origin) for s in sel]}
        for _, inst, sel in candidates[:max_neighbors]
    ]


def _gap_meta(history: List[dict], future: List[dict], missing: List[dict], origin: Sequence[float]) -> dict:
    left = history[-1]
    right = future[0]
    disp = math.hypot(right["translation"][0] - left["translation"][0], right["translation"][1] - left["translation"][1])
    dh = abs(wrap_angle(right["yaw"] - left["yaw"]))
    duration = (right["timestamp"] - left["timestamp"]) / 1e6
    return {
        "duration": float(duration),
        "displacement": float(disp),
        "heading_change": float(dh),
        "num_missing": int(len(missing)),
        "origin": [float(origin[0]), float(origin[1]), float(origin[2])],
    }


def make_pseudo_gaps(
    nusc: NuScenes,
    scene_tokens: Iterable[str],
    classes: Sequence[str],
    history_frames: int = 5,
    future_frames: int = 5,
    min_gap_frames: int = 4,
    max_gap_frames: int = 12,
    max_gaps_per_instance: int = 4,
    min_gap_distance: float = 3.0,
    max_ego_distance: float = 50.0,
    seed: int = 0,
) -> List[dict]:
    """Create pseudo-occlusion gaps from contiguous GT annotations.

    The hidden middle annotations are the GT targets.  Endpoints are kept.
    """
    rng = random.Random(seed)
    gaps: List[dict] = []
    for scene_token in scene_tokens:
        samples = scene_samples(nusc, scene_token)
        all_tracks = build_scene_tracks(
            nusc, scene_token, sorted(set(NEIGHBOR_CLASSES) | set(classes)))[1]
        target = set(classes)
        scene_tracks = {k: v for k, v in all_tracks.items()
                        if v and v[0]["class_name"] in target}
        for instance_token, states in scene_tracks.items():
            if len(states) < history_frames + min_gap_frames + future_frames:
                continue
            candidates = []
            for start in range(history_frames, len(states) - future_frames - min_gap_frames + 1):
                for gap_frames in range(min_gap_frames, max_gap_frames + 1):
                    if start + gap_frames + future_frames > len(states):
                        break
                    end = start + gap_frames + future_frames
                    # All history / gap / future states must be contiguous keyframes.
                    if any(states[i + 1]["frame_idx"] != states[i]["frame_idx"] + 1
                           for i in range(start - history_frames, end - 1)):
                        continue
                    left = states[start - 1]
                    right = states[start + gap_frames]
                    disp = math.hypot(right["translation"][0] - left["translation"][0],
                                      right["translation"][1] - left["translation"][1])
                    if disp < min_gap_distance:
                        continue
                    sample = samples[left["frame_idx"]]
                    ego_dist = ego_distance(nusc, sample, left["translation"][:2])
                    if ego_dist > max_ego_distance:
                        continue
                    candidates.append((start, gap_frames, ego_dist))
            rng.shuffle(candidates)
            selected = []
            spans = []
            for start, gap_frames, ego_dist in candidates:
                lo, hi = start, start + gap_frames - 1
                if any(not (hi < s or lo > e) for s, e in spans):
                    continue
                selected.append((start, gap_frames, ego_dist))
                spans.append((lo, hi))
                if len(selected) >= max_gaps_per_instance:
                    break
            for start, gap_frames, ego_dist in selected:
                history = states[start - history_frames:start]
                missing = states[start:start + gap_frames]
                future = states[start + gap_frames:start + gap_frames + future_frames]
                origin = history[-1]["translation"][:2] + [history[-1]["yaw"]]
                rec = {
                    "gap_id": f"{scene_token}:{instance_token}:{history[-1]['frame_idx']}:{future[0]['frame_idx']}",
                    "scene_token": scene_token,
                    "instance_token": instance_token,
                    "class_name": missing[0]["class_name"],
                    "gap_type": "pseudo",
                    "history": [_add_local(s, origin) for s in history],
                    "future": [_add_local(s, origin) for s in future],
                    "missing": [_add_local(s, origin) for s in missing],
                    "neighbors": _collect_neighbors(
                        all_tracks, instance_token, origin,
                        history[0]["timestamp"], future[-1]["timestamp"],
                    ),
                }
                rec["meta"] = _gap_meta(history, future, missing, origin)
                rec["meta"]["ego_distance"] = float(ego_dist)
                gaps.append(rec)
    return gaps


def make_real_gaps(
    nusc: NuScenes,
    scene_tokens: Iterable[str],
    classes: Sequence[str],
    history_frames: int = 5,
    future_frames: int = 5,
    min_gap_time: float = 1.8,
    min_gap_distance: float = 3.0,
    max_ego_distance: float = 50.0,
) -> List[dict]:
    """Real temporary gaps: no annotation in the middle, endpoints observed."""
    gaps: List[dict] = []
    for scene_token in scene_tokens:
        samples = scene_samples(nusc, scene_token)
        all_tracks = build_scene_tracks(
            nusc, scene_token, sorted(set(NEIGHBOR_CLASSES) | set(classes)))[1]
        target = set(classes)
        scene_tracks = {k: v for k, v in all_tracks.items()
                        if v and v[0]["class_name"] in target}
        for instance_token, states in scene_tracks.items():
            for i in range(1, len(states)):
                left, right = states[i - 1], states[i]
                if right["frame_idx"] - left["frame_idx"] <= 1:
                    continue
                duration = (right["timestamp"] - left["timestamp"]) / 1e6
                disp = math.hypot(right["translation"][0] - left["translation"][0],
                                  right["translation"][1] - left["translation"][1])
                if duration < min_gap_time or disp < min_gap_distance:
                    continue
                if i - history_frames < 0 or i + future_frames > len(states):
                    continue
                sample = samples[left["frame_idx"]]
                ego_dist = ego_distance(nusc, sample, left["translation"][:2])
                if ego_dist > max_ego_distance:
                    continue
                history = states[i - history_frames:i]
                future = states[i:i + future_frames]
                missing = [s for s in samples[left["frame_idx"] + 1:right["frame_idx"]]
                           if s["timestamp"] not in {left["timestamp"], right["timestamp"]}]
                origin = history[-1]["translation"][:2] + [history[-1]["yaw"]]
                rec = {
                    "gap_id": f"{scene_token}:{instance_token}:{left['frame_idx']}:{right['frame_idx']}",
                    "scene_token": scene_token,
                    "instance_token": instance_token,
                    "class_name": left["class_name"],
                    "gap_type": "real",
                    "history": [_add_local(s, origin) for s in history],
                    "future": [_add_local(s, origin) for s in future],
                    "missing": [
                        {"timestamp": int(s["timestamp"]), "sample_token": s["token"], "gt_available": False}
                        for s in missing
                    ],
                    "neighbors": _collect_neighbors(
                        all_tracks, instance_token, origin,
                        history[0]["timestamp"], future[-1]["timestamp"],
                    ),
                }
                rec["meta"] = _gap_meta(history, future, [], origin)
                rec["meta"]["ego_distance"] = float(ego_dist)
                gaps.append(rec)
    return gaps


def save_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=0, ensure_ascii=False)


def summarize_gaps(gaps: Sequence[dict]) -> dict:
    by_class = defaultdict(int)
    by_type = defaultdict(int)
    durations = []
    for g in gaps:
        by_class[g["class_name"]] += 1
        by_type[g["gap_type"]] += 1
        durations.append(g["meta"]["duration"])
    return {
        "num_gaps": len(gaps),
        "by_class": dict(by_class),
        "by_type": dict(by_type),
        "duration_mean": float(np.mean(durations)) if durations else 0.0,
        "duration_p90": float(np.percentile(durations, 90)) if durations else 0.0,
    }
