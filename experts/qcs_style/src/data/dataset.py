"""Torch dataset for QCStyle gap completion."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

CLASS_TO_ID = {
    "car": 0, "truck": 1, "bus": 2, "trailer": 3, "construction_vehicle": 4,
    "pedestrian": 5, "motorcycle": 6, "bicycle": 7, "traffic_cone": 8, "barrier": 9,
}


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _local(state: dict, origin: Sequence[float]):
    if "local_translation" in state:
        x, y = state["local_translation"][:2]
        yaw = state["local_yaw"]
    else:
        ox, oy, oyaw = origin
        dx = state["translation"][0] - ox
        dy = state["translation"][1] - oy
        c, s = math.cos(oyaw), math.sin(oyaw)
        x = c * dx + s * dy
        y = -s * dx + c * dy
        yaw = _wrap(state["yaw"] - oyaw)
    vx, vy = state.get("velocity", [0.0, 0.0])
    ox, oy, oyaw = origin
    c, s = math.cos(oyaw), math.sin(oyaw)
    lvx = c * vx + s * vy
    lvy = -s * vx + c * vy
    return float(x), float(y), float(yaw), float(lvx), float(lvy)


def _state_feat(state: dict, origin: Sequence[float], origin_ts: int) -> List[float]:
    x, y, yaw, vx, vy = _local(state, origin)
    dt = (state["timestamp"] - origin_ts) / 1e6
    return [x, y, math.cos(yaw), math.sin(yaw), vx, vy, dt]


def _hermite_bridge(history, future, missing, origin):
    left, right = history[-1], future[0]
    lx, ly, lyaw, lvx, lvy = _local(left, origin)
    rx, ry, ryaw, rvx, rvy = _local(right, origin)
    t0, t1 = left["timestamp"], right["timestamp"]
    T = max((t1 - t0) / 1e6, 1e-3)
    out = np.zeros((len(missing), 3), dtype=np.float32)
    for i, m in enumerate(missing):
        u = min(max((m["timestamp"] - t0) / (t1 - t0), 0.0), 1.0)
        h00 = 2 * u ** 3 - 3 * u ** 2 + 1
        h10 = u ** 3 - 2 * u ** 2 + u
        h01 = -2 * u ** 3 + 3 * u ** 2
        h11 = u ** 3 - u ** 2
        x = h00 * lx + h10 * T * lvx + h01 * rx + h11 * T * rvx
        y = h00 * ly + h10 * T * lvy + h01 * ry + h11 * T * rvy
        yaw = _wrap(lyaw + u * _wrap(ryaw - lyaw))
        out[i] = [x, y, yaw]
    return out


class GapDataset(Dataset):
    def __init__(self, gaps_path: str | Path, history_frames: int = 5, future_frames: int = 5,
                 max_missing: int = 12, max_lanes: int = 24, points_per_lane: int = 20,
                 max_neighbors: int = 8, max_neighbor_states: int = 10,
                 require_gt: bool = True):
        data = json.loads(Path(gaps_path).read_text(encoding="utf-8"))
        gaps = data.get("gaps", [])
        if require_gt:
            gaps = [g for g in gaps if any("translation" in m for m in g.get("missing", []))]
        self.gaps = gaps
        self.history_frames = history_frames
        self.future_frames = future_frames
        self.max_missing = max_missing
        self.max_lanes = max_lanes
        self.points_per_lane = points_per_lane
        self.max_neighbors = max_neighbors
        self.max_neighbor_states = max_neighbor_states

    def __len__(self):
        return len(self.gaps)

    def __getitem__(self, idx: int) -> dict:
        g = self.gaps[idx]
        history = g["history"][-self.history_frames:]
        future = g["future"][:self.future_frames]
        origin = g["meta"]["origin"]
        origin_ts = history[-1]["timestamp"]

        hist = np.zeros((self.history_frames, 7), dtype=np.float32)
        hist_mask = np.zeros((self.history_frames,), dtype=np.float32)
        for i, s in enumerate(history):
            hist[i] = _state_feat(s, origin, origin_ts)
            hist_mask[i] = 1.0

        fut = np.zeros((self.future_frames, 7), dtype=np.float32)
        fut_mask = np.zeros((self.future_frames,), dtype=np.float32)
        for i, s in enumerate(future):
            fut[i] = _state_feat(s, origin, origin_ts)
            fut_mask[i] = 1.0

        missing = g.get("missing", [])
        q_t = np.zeros((self.max_missing,), dtype=np.float32)
        q_mask = np.zeros((self.max_missing,), dtype=np.float32)
        gt = np.zeros((self.max_missing, 4), dtype=np.float32)
        gt_mask = np.zeros((self.max_missing,), dtype=np.float32)
        for i, s in enumerate(missing[:self.max_missing]):
            q_t[i] = (s["timestamp"] - origin_ts) / 1e6
            q_mask[i] = 1.0
            if "translation" in s:
                x, y, yaw, _, _ = _local(s, origin)
                gt[i] = [x, y, math.cos(yaw), math.sin(yaw)]
                gt_mask[i] = 1.0

        bridge = np.zeros((self.max_missing, 3), dtype=np.float32)
        if len(missing) > 0:
            b = _hermite_bridge(history, future, missing[:self.max_missing], origin)
            bridge[:len(b)] = b

        mp = np.zeros((self.max_lanes, self.points_per_lane, 4), dtype=np.float32)
        mm = np.zeros((self.max_lanes, self.points_per_lane), dtype=np.float32)
        for i, lane in enumerate(g.get("map_polylines", [])[:self.max_lanes]):
            pts = np.asarray(lane["points"], dtype=np.float32)[:self.points_per_lane]
            mask = np.asarray(lane["mask"], dtype=np.float32)[:self.points_per_lane]
            mp[i, :len(pts)] = pts
            mm[i, :len(pts)] = mask

        # Neighbor tokens: [N, S, 7], [N, S], [N].
        nb = np.zeros((self.max_neighbors, self.max_neighbor_states, 7), dtype=np.float32)
        nbm = np.zeros((self.max_neighbors, self.max_neighbor_states), dtype=np.float32)
        nbc = np.zeros((self.max_neighbors,), dtype=np.int64)
        neighbors = g.get("neighbors", [])[:self.max_neighbors]
        for ni, neighbor in enumerate(neighbors):
            nbc[ni] = CLASS_TO_ID.get(neighbor.get("class_name", "car"), 0)
            for si, s in enumerate(neighbor.get("states", [])[:self.max_neighbor_states]):
                nb[ni, si] = _state_feat(s, origin, origin_ts)
                nbm[ni, si] = 1.0

        # Neighbor positions at each missing query timestamp: [M, N, 4]
        # (x, y, mask, half-diagonal radius).
        nat = np.zeros((self.max_missing, self.max_neighbors, 4), dtype=np.float32)
        for mi, m in enumerate(missing[:self.max_missing]):
            for ni, neighbor in enumerate(neighbors):
                best = None
                best_dt = 1e9
                for s in neighbor.get("states", []):
                    dt = abs(s["timestamp"] - m["timestamp"])
                    if dt < best_dt:
                        best_dt, best = dt, s
                if best is not None and best_dt <= 600_000:
                    x, y, _, _, _ = _local(best, origin)
                    w, l = best.get("size", [3.0, 3.0, 1.0])[:2]
                    nat[mi, ni] = [x, y, 1.0, 0.5 * math.hypot(w, l)]

        class_id = CLASS_TO_ID.get(g.get("class_name", "car"), 0)
        last = history[-1]
        first_fut = future[0]
        return {
            "gap_id": g["gap_id"],
            "hist": torch.from_numpy(hist),
            "hist_mask": torch.from_numpy(hist_mask),
            "fut": torch.from_numpy(fut),
            "fut_mask": torch.from_numpy(fut_mask),
            "query_t": torch.from_numpy(q_t),
            "query_mask": torch.from_numpy(q_mask),
            "gt": torch.from_numpy(gt),
            "gt_mask": torch.from_numpy(gt_mask),
            "bridge": torch.from_numpy(bridge),
            "map": torch.from_numpy(mp),
            "map_mask": torch.from_numpy(mm),
            "neighbors": torch.from_numpy(nb),
            "neighbor_mask": torch.from_numpy(nbm),
            "neighbor_class": torch.from_numpy(nbc),
            "neighbor_at_query": torch.from_numpy(nat),
            "class_id": torch.tensor(class_id, dtype=torch.long),
            "missing": [{"sample_token": s["sample_token"], "timestamp": s.get("timestamp")}
                        for s in missing[:self.max_missing]],
            "origin": torch.tensor(origin, dtype=torch.float32),
            "class_name": g.get("class_name", "car"),
            "gap_type": g.get("gap_type", "pseudo"),
            "scene_token": g.get("scene_token", ""),
            "instance_token": g.get("instance_token", ""),
            "size": torch.tensor(last["size"], dtype=torch.float32),
            "hist_last_global": torch.tensor(
                [*last["translation"][:3], last["yaw"]], dtype=torch.float32),
            "fut_first_global": torch.tensor(
                [*first_fut["translation"][:3], first_fut["yaw"]], dtype=torch.float32),
            "t_right": torch.tensor(float(fut[0, 6]), dtype=torch.float32),
        }


def build_datasets(train_path, val_path, **kwargs):
    return GapDataset(train_path, **kwargs), GapDataset(val_path, **kwargs)
