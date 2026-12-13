"""LAFormer terminal expert.

Uses a lightweight history-only checkpoint. If the checkpoint is missing and
fallback is allowed, it falls back to CTRA terminal extrapolation explicitly.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from completion.nusc_utils import (
    local_to_global,
    make_rotation,
    state_size,
    wrap_angle,
)
from experts.ctra import terminal_fallback_frames
from experts.laformer.dataset import _state_feat
from experts.laformer.model import CLASS_TO_ID, LAFormerLite


class LAFormerExpert:
    name = "laformer"

    def __init__(self, ckpt: str | Path | None = None, device: str = "cuda:0",
                 allow_fallback: bool = True):
        self.ckpt = Path(ckpt) if ckpt else None
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.allow_fallback = allow_fallback
        self.model = None
        self.cfg = {}
        self._load()

    def _load(self):
        if self.ckpt is None or not self.ckpt.exists():
            return
        # Load on CPU: map_location=cuda goes through torch's Python-side CUDA
        # init, which is unstable in this environment. Move the model afterwards.
        ckpt = torch.load(self.ckpt, map_location="cpu")
        self.cfg = ckpt.get("config", {})
        mc = self.cfg.get("model", {})
        self.model = LAFormerLite(
            hidden=mc.get("hidden", 128),
            heads=mc.get("heads", 4),
            layers=mc.get("layers", 3),
            encoder_layers=mc.get("encoder_layers", 2),
            history_frames=mc.get("history_frames", 5),
            horizon=mc.get("horizon", 6),
            num_classes=mc.get("num_classes", 10),
            dropout=mc.get("dropout", 0.1),
        ).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

    def predict(self, target: dict, cfg: dict) -> list[dict]:
        if target.get("gap_type") != "terminal":
            raise ValueError("LAFormer only handles terminal gaps")
        if self.model is None:
            if not self.allow_fallback:
                raise RuntimeError(f"LAFormer checkpoint not found: {self.ckpt}")
            return terminal_fallback_frames(target, cfg)

        h = int(self.model.history_frames)
        horizon = int(self.model.horizon)
        hist_states = target.get("history", [])[-h:]
        missing = target.get("missing", [])[:horizon]
        if not hist_states or not missing:
            return []
        origin = target["meta"]["origin"]
        origin_ts = int(hist_states[-1]["timestamp"])
        hist = torch.zeros(1, h, 7, device=self.device)
        hist_mask = torch.zeros(1, h, device=self.device)
        off = h - len(hist_states)
        for i, s in enumerate(hist_states):
            hist[0, off + i] = torch.tensor(
                _state_feat(s, float(origin[2]), origin_ts), device=self.device)
            hist_mask[0, off + i] = 1.0
        query_t = torch.tensor(
            [[(int(m["timestamp"]) - origin_ts) / 1e6 for m in missing]],
            device=self.device)
        query_mask = torch.ones(1, len(missing), device=self.device)
        class_id = torch.tensor(
            [CLASS_TO_ID.get(target["class_name"], 0)], device=self.device)
        with torch.no_grad():
            pred, conf = self.model(hist, hist_mask, query_t, query_mask, class_id)
        pred = pred[0].cpu().numpy()
        conf = conf[0].cpu().numpy()
        last = hist_states[-1]
        size = state_size(last)
        z = float(last["translation"][2])
        frames = []
        for i, m in enumerate(missing):
            x, y, c, s = pred[i]
            yaw = wrap_angle(math.atan2(float(s), float(c)) + float(origin[2]))
            gx, gy = local_to_global(float(x), float(y), origin)
            frames.append({
                "gap_id": target["gap_id"],
                "scene_token": target["scene_token"],
                "instance_token": target["instance_token"],
                "class_name": target["class_name"],
                "gap_type": target["gap_type"],
                "sample_token": m["sample_token"],
                "timestamp": int(m["timestamp"]),
                "translation": [float(gx), float(gy), z],
                "size": size,
                "rotation": make_rotation(yaw),
                "yaw": yaw,
                "confidence": float(conf[i]),
                "provenance": "extrapolated",
                "expert": "laformer",
            })
        return frames
