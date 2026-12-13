"""Dataset for the LAFormer terminal expert."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from experts.laformer.model import CLASS_TO_ID


def _state_feat(state: dict, origin_yaw: float, origin_ts: int) -> list[float]:
    x, y = state["local_translation"][:2]
    yaw = float(state.get("local_yaw", state.get("yaw", 0.0)))
    vx, vy = state.get("velocity", [0.0, 0.0])
    c, s = math.cos(origin_yaw), math.sin(origin_yaw)
    lvx, lvy = c * vx + s * vy, -s * vx + c * vy
    dt = (int(state["timestamp"]) - origin_ts) / 1e6
    return [float(x), float(y), math.cos(yaw), math.sin(yaw), float(lvx), float(lvy), float(dt)]


class TerminalDataset(Dataset):
    def __init__(self, path: str | Path, history_frames: int = 5, horizon: int = 6):
        self.gaps = json.loads(Path(path).read_text(encoding="utf-8")).get("gaps", [])
        self.history_frames = history_frames
        self.horizon = horizon

    def __len__(self):
        return len(self.gaps)

    def __getitem__(self, idx):
        g = self.gaps[idx]
        history = g["history"][-self.history_frames:]
        origin = g["meta"]["origin"]
        origin_yaw = float(origin[2])
        origin_ts = int(g.get("origin_ts", history[-1]["timestamp"]))
        hist = np.zeros((self.history_frames, 7), dtype=np.float32)
        hist_mask = np.zeros((self.history_frames,), dtype=np.float32)
        off = self.history_frames - len(history)
        for i, s in enumerate(history):
            hist[off + i] = _state_feat(s, origin_yaw, origin_ts)
            hist_mask[off + i] = 1.0
        future = g["missing"][:self.horizon]
        query_t = np.zeros((self.horizon,), dtype=np.float32)
        gt = np.zeros((self.horizon, 4), dtype=np.float32)
        gt_mask = np.zeros((self.horizon,), dtype=np.float32)
        for i, s in enumerate(future):
            query_t[i] = (int(s["timestamp"]) - origin_ts) / 1e6
            x, y = s["local_translation"][:2]
            yaw = float(s["local_yaw"])
            gt[i] = [x, y, math.cos(yaw), math.sin(yaw)]
            gt_mask[i] = 1.0
        return {
            "hist": torch.from_numpy(hist),
            "hist_mask": torch.from_numpy(hist_mask),
            "query_t": torch.from_numpy(query_t),
            "query_mask": torch.from_numpy(gt_mask),
            "gt": torch.from_numpy(gt),
            "gt_mask": torch.from_numpy(gt_mask),
            "class_id": torch.tensor(CLASS_TO_ID.get(g["class_name"], 0), dtype=torch.long),
            "gap_id": g["gap_id"],
        }
