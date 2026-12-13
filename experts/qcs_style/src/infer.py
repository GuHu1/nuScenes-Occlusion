#!/usr/bin/env python3
"""Run QCStyle inference and write unified gap predictions."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from data.dataset import GapDataset  # noqa: E402
from models.qcs_style import QCStyle  # noqa: E402


def collate_fn(batch_list):
    missing = [b["missing"] for b in batch_list]
    rest = [{k: v for k, v in b.items() if k != "missing"} for b in batch_list]
    out = default_collate(rest)
    out["missing"] = missing
    return out


def load_model(ckpt_path, device):
    # Load on CPU: map_location=cuda goes through torch's Python-side CUDA init,
    # which is unstable in this environment. Move the model afterwards.
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt.get("config", {})
    mc = cfg.get("model", {})
    model = QCStyle(
        hidden=mc.get("hidden", 160),
        heads=mc.get("heads", 8),
        layers=mc.get("layers", 6),
        encoder_layers=mc.get("encoder_layers", 2),
        max_history=mc.get("max_history", 5),
        max_future=mc.get("max_future", 5),
        max_missing=mc.get("max_missing", 12),
        max_lanes=mc.get("max_lanes", 24),
        points_per_lane=mc.get("points_per_lane", 20),
        max_neighbors=mc.get("max_neighbors", 8),
        max_neighbor_states=mc.get("max_neighbor_states", 10),
        num_classes=mc.get("num_classes", 10),
        dropout=mc.get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--gaps", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)
    ds = GapDataset(args.gaps, require_gt=False)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    num_workers=args.num_workers, pin_memory=True,
                    collate_fn=collate_fn)

    out = {"predictions": []}
    with torch.no_grad():
        for batch in dl:
            hist = batch["hist"].to(device)
            fut = batch["fut"].to(device)
            map_pts = batch["map"].to(device)
            pred, conf = model(
                hist, batch["hist_mask"].to(device),
                fut, batch["fut_mask"].to(device),
                batch["query_t"].to(device), batch["query_mask"].to(device),
                map_pts, batch["map_mask"].to(device),
                batch["bridge"].to(device),
                batch["neighbors"].to(device), batch["neighbor_mask"].to(device),
                batch["neighbor_class"].to(device),
                batch["class_id"].to(device),
            )
            pred = pred.cpu().numpy()
            conf = conf.cpu().numpy()
            origins = batch["origin"].cpu().numpy()
            sizes = batch["size"].cpu().numpy()
            hist_last = batch["hist_last_global"].cpu().numpy()
            fut_first = batch["fut_first_global"].cpu().numpy()
            t_right_all = batch["t_right"].cpu().numpy()
            query_t = batch["query_t"].cpu().numpy()
            for i, gap_id in enumerate(batch["gap_id"]):
                ox, oy, oyaw = origins[i]
                c, s = math.cos(oyaw), math.sin(oyaw)
                hl, ff = hist_last[i], fut_first[i]
                z_left, z_right = float(hl[2]), float(ff[2])
                t_right = max(float(t_right_all[i]), 1e-3)
                prev_gx, prev_gy, prev_t = float(hl[0]), float(hl[1]), 0.0
                frames = []
                missing = batch["missing"][i]
                if isinstance(missing, dict):
                    def _scalar(v):
                        return int(v.item()) if torch.is_tensor(v) else v
                    missing = [
                        {"sample_token": str(t), "timestamp": _scalar(ts)}
                        for t, ts in zip(missing["sample_token"], missing["timestamp"])
                    ]
                qmask = batch["query_mask"][i].numpy()
                for j, m in enumerate(missing):
                    if j >= pred.shape[1] or qmask[j] < 0.5:
                        continue
                    x, y, cos, sin = pred[i, j]
                    gx = c * x - s * y + ox
                    gy = s * x + c * y + oy
                    yaw = math.atan2(sin, cos) + oyaw
                    yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
                    t_rel = float(query_t[i, j])
                    alpha = min(max(t_rel / t_right, 0.0), 1.0)
                    gz = z_left + (z_right - z_left) * alpha
                    dt = max(t_rel - prev_t, 1e-3)
                    vx = (gx - prev_gx) / dt
                    vy = (gy - prev_gy) / dt
                    prev_gx, prev_gy, prev_t = gx, gy, t_rel
                    frames.append({
                        "sample_token": m["sample_token"],
                        "timestamp": m.get("timestamp"),
                        "translation": [float(gx), float(gy), float(gz)],
                        "rotation": [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)],
                        "yaw": float(yaw),
                        "velocity": [float(vx), float(vy)],
                        "size": [float(v) for v in sizes[i]],
                        "tracking_id": batch["instance_token"][i],
                        "tracking_name": batch["class_name"][i],
                        "confidence": float(conf[i, j]) if j < conf.shape[1] else 1.0,
                    })
                out["predictions"].append({
                    "gap_id": gap_id,
                    "scene_token": batch["scene_token"][i],
                    "instance_token": batch["instance_token"][i],
                    "class_name": batch["class_name"][i],
                    "gap_type": batch["gap_type"][i],
                    "size": [float(v) for v in sizes[i]],
                    "frames": frames,
                })
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=0)
    print(f"wrote {args.out}: {sum(len(p['frames']) for p in out['predictions'])} boxes",
          flush=True)


if __name__ == "__main__":
    main()
