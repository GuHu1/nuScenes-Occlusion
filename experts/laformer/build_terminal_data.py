#!/usr/bin/env python3
"""Build pseudo-terminal training data for the LAFormer expert."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from completion.nusc_utils import load_config, load_nusc, save_json, split_scene_tokens

CLASSES = ["car", "truck", "bus", "trailer", "construction_vehicle",
           "pedestrian", "motorcycle", "bicycle"]


def build_split(nusc, scene_tokens, history_frames: int, horizon: int,
                stride: int) -> list[dict]:
    from common.nuscenes_gaps import (
        NEIGHBOR_CLASSES, _add_local, build_scene_tracks, scene_samples,
    )
    out = []
    for scene_token in scene_tokens:
        samples = scene_samples(nusc, scene_token)
        tracks = build_scene_tracks(
            nusc, scene_token, sorted(set(NEIGHBOR_CLASSES) | set(CLASSES)))[1]
        for inst, states in tracks.items():
            if not states or states[0]["class_name"] not in CLASSES:
                continue
            for end in range(0, len(states) - horizon, stride):
                history = states[max(0, end - history_frames + 1):end + 1]
                future = states[end + 1:end + 1 + horizon]
                if len(future) != horizon:
                    continue
                if any(future[j]["frame_idx"] != future[0]["frame_idx"] + j
                       for j in range(horizon)):
                    continue
                origin = history[-1]["translation"][:2] + [history[-1]["yaw"]]
                origin_ts = int(history[-1]["timestamp"])
                missing = []
                for s in future:
                    item = _add_local(s, origin)
                    item["timestamp"] = int(s["timestamp"])
                    item["sample_token"] = s["sample_token"]
                    missing.append(item)
                out.append({
                    "gap_id": f"{scene_token}:{inst}:{states[end]['frame_idx']}:laformer",
                    "scene_token": scene_token,
                    "instance_token": inst,
                    "class_name": states[end]["class_name"],
                    "history": [_add_local(s, origin) for s in history],
                    "missing": missing,
                    "origin_ts": origin_ts,
                    "meta": {"origin": [float(origin[0]), float(origin[1]), float(origin[2])]},
                })
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/completion.yaml")
    p.add_argument("--data-root", default=None)
    p.add_argument("--history-frames", type=int, default=None)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--out-dir", default="experts/laformer/data")
    args = p.parse_args()

    cfg = load_config(args.config)
    project = cfg.get("project", {})
    history_frames = args.history_frames or int(project.get("history_frames", 5))
    horizon = args.horizon or int(project.get("terminal_frames", 6))
    nusc = load_nusc(cfg, args.data_root)
    scenes = split_scene_tokens(nusc, cfg)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        if split not in scenes:
            continue
        gaps = build_split(nusc, scenes[split], history_frames, horizon,
                           args.stride)
        path = out_dir / f"laformer_terminal_{split}.json"
        save_json(path, {"meta": {"split": split, "count": len(gaps)}, "gaps": gaps})
        counts = Counter(g["class_name"] for g in gaps)
        print(f"[laformer] {split}: {len(gaps)} samples {dict(counts)}", flush=True)


if __name__ == "__main__":
    main()
