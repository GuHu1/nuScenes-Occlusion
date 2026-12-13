#!/usr/bin/env python3
"""Build temporary and terminal completion targets from nuScenes GT."""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from completion.nusc_utils import (
    load_config,
    load_nusc,
    save_json,
    split_scene_tokens,
)


def decide_route(duration: float, heading_change: float, n_history: int,
                 n_future: int, n_missing: int, cfg: dict) -> str:
    routing = cfg.get("routing", {})
    max_missing = int(cfg.get("project", {}).get("max_qcs_missing", 12))
    if n_history < 2 or n_future < 2:
        return "ctra"
    if n_missing > max_missing:
        return "ctra"
    if (duration <= float(routing.get("short_duration", 3.0))
            and heading_change <= float(routing.get("straight_heading", 0.2))):
        return "ctra"
    return "qcs"


def build_scene_targets(nusc, scene_token: str, split: str, cfg: dict) -> list[dict]:
    from common.nuscenes_gaps import (
        NEIGHBOR_CLASSES,
        _add_local,
        _collect_neighbors,
        _gap_meta,
        build_scene_tracks,
        ego_distance,
        scene_samples,
    )

    project = cfg.get("project", {})
    classes = list(project.get("classes", []))
    history_frames = int(project.get("history_frames", 5))
    future_frames = int(project.get("future_frames", 5))
    terminal_frames = int(project.get("terminal_frames", 6))
    max_ego = float(project.get("max_ego_distance", 50.0))

    samples = scene_samples(nusc, scene_token)
    all_tracks = build_scene_tracks(
        nusc, scene_token, sorted(set(NEIGHBOR_CLASSES) | set(classes)))[1]
    scene_tracks = {
        k: v for k, v in all_tracks.items()
        if v and v[0]["class_name"] in set(classes)
    }
    targets: list[dict] = []

    for instance_token, states in scene_tracks.items():
        # Temporary gaps between two annotated frames.
        for i in range(1, len(states)):
            left, right = states[i - 1], states[i]
            if right["frame_idx"] - left["frame_idx"] <= 1:
                continue
            missing_samples = samples[left["frame_idx"] + 1:right["frame_idx"]]
            if not missing_samples:
                continue
            history = states[max(0, i - history_frames):i]
            future = states[i:i + future_frames]
            if not history or not future:
                continue
            origin = left["translation"][:2] + [left["yaw"]]
            ego = ego_distance(nusc, samples[left["frame_idx"]], left["translation"][:2])
            if ego > max_ego:
                continue
            missing = [
                {"sample_token": s["token"], "timestamp": int(s["timestamp"]),
                 "gt_available": False}
                for s in missing_samples
            ]
            rec = {
                "gap_id": f"{scene_token}:{instance_token}:{left['frame_idx']}:{right['frame_idx']}",
                "scene_token": scene_token,
                "instance_token": instance_token,
                "class_name": left["class_name"],
                "split": split,
                "gap_type": "temporary",
                "history": [_add_local(s, origin) for s in history],
                "future": [_add_local(s, origin) for s in future],
                "missing": missing,
                "neighbors": _collect_neighbors(
                    all_tracks, instance_token, origin,
                    history[0]["timestamp"], future[-1]["timestamp"]),
                "anchors": {
                    "left_translation": [float(v) for v in left["translation"]],
                    "right_translation": [float(v) for v in right["translation"]],
                    "size": [float(v) for v in left["size"]],
                },
            }
            rec["meta"] = _gap_meta(history, future, missing, origin)
            rec["meta"]["ego_distance"] = float(ego)
            rec["route"] = decide_route(
                rec["meta"]["duration"], rec["meta"]["heading_change"],
                len(history), len(future), len(missing), cfg)
            targets.append(rec)

        # Terminal gap after the last annotation.
        last = states[-1]
        start = last["frame_idx"] + 1
        end = min(start + terminal_frames, len(samples))
        terminal_samples = samples[start:end]
        if not terminal_samples:
            continue
        origin = last["translation"][:2] + [last["yaw"]]
        ego = ego_distance(nusc, samples[last["frame_idx"]], last["translation"][:2])
        if ego > max_ego:
            continue
        history = states[-history_frames:]
        missing = [
            {"sample_token": s["token"], "timestamp": int(s["timestamp"]),
             "gt_available": False}
            for s in terminal_samples
        ]
        rec = {
            "gap_id": f"{scene_token}:{instance_token}:{last['frame_idx']}:terminal",
            "scene_token": scene_token,
            "instance_token": instance_token,
            "class_name": last["class_name"],
            "split": split,
            "gap_type": "terminal",
            "history": [_add_local(s, origin) for s in history],
            "future": [],
            "missing": missing,
            "neighbors": _collect_neighbors(
                all_tracks, instance_token, origin,
                history[0]["timestamp"], last["timestamp"]),
            "anchors": {
                "left_translation": [float(v) for v in last["translation"]],
                "right_translation": None,
                "size": [float(v) for v in last["size"]],
            },
            "route": "laformer",
        }
        rec["meta"] = {
            "duration": (terminal_samples[-1]["timestamp"] - last["timestamp"]) / 1e6,
            "displacement": 0.0,
            "heading_change": 0.0,
            "num_missing": len(missing),
            "origin": [float(origin[0]), float(origin[1]), float(origin[2])],
            "ego_distance": float(ego),
        }
        targets.append(rec)
    return targets


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/completion.yaml")
    p.add_argument("--data-root", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--split", default=None, help="train,val")
    p.add_argument("--scene", default=None, help="scene name or token")
    p.add_argument("--max-scenes", type=int, default=None,
                   help="limit scenes per split for debugging")
    args = p.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out or cfg.get("paths", {}).get("targets", "outputs/work/completion_targets.json"))

    print("[targets] loading nuScenes ...", flush=True)
    nusc = load_nusc(cfg, args.data_root)
    print("[targets] nuScenes loaded", flush=True)

    scene_map = split_scene_tokens(nusc, cfg)
    if args.split:
        wanted = {s.strip() for s in args.split.split(",") if s.strip()}
        scene_map = {k: v for k, v in scene_map.items() if k in wanted}
        if not scene_map:
            raise SystemExit(f"unknown split: {args.split}")

    if args.scene:
        token = args.scene
        if token not in {s["token"] for s in nusc.scene}:
            token = next((s["token"] for s in nusc.scene
                          if s["name"] == args.scene), "")
        if not token:
            raise SystemExit(f"unknown scene: {args.scene}")
        scene_map = {k: [t for t in v if t == token] for k, v in scene_map.items()}
        scene_map = {k: v for k, v in scene_map.items() if v}
        if not scene_map:
            raise SystemExit(f"scene not in configured splits: {args.scene}")

    if args.max_scenes is not None:
        scene_map = {k: v[:max(0, args.max_scenes)] for k, v in scene_map.items()}

    targets: list[dict] = []
    counts = Counter()
    started = time.time()
    for split, scene_tokens in scene_map.items():
        print(f"[targets] {split}: {len(scene_tokens)} scenes", flush=True)
        split_started = time.time()
        for idx, scene_token in enumerate(scene_tokens, 1):
            scene_name = nusc.get("scene", scene_token)["name"]
            scene_started = time.time()
            scene_targets = build_scene_targets(nusc, scene_token, split, cfg)
            targets.extend(scene_targets)
            for t in scene_targets:
                counts[f"split:{split}"] += 1
                counts[f"gap_type:{t['gap_type']}"] += 1
                counts[f"route:{t['route']}"] += 1
                counts[f"class:{t['class_name']}"] += 1
            print(
                f"[targets] {split} {idx}/{len(scene_tokens)} {scene_name} "
                f"+{len(scene_targets)} total={len(targets)} "
                f"scene={time.time() - scene_started:.1f}s "
                f"elapsed={time.time() - split_started:.0f}s",
                flush=True,
            )
        print(f"[targets] {split}: done, total={len(targets)}, "
              f"{time.time() - split_started:.0f}s", flush=True)

    save_json(out, {
        "meta": {
            "version": cfg.get("project", {}).get("version", "v1.0-trainval"),
            "classes": cfg.get("project", {}).get("classes", []),
            "counts": dict(sorted(counts.items())),
        },
        "gaps": targets,
    })
    print(f"[targets] wrote {out}: {len(targets)} gaps, "
          f"{time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
