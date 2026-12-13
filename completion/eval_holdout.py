#!/usr/bin/env python3
"""Holdout reconstruction evaluation for the completion experts.

The protocol follows BeyondSight's annotation-quality check:
mask observable trajectory intervals, reconstruct them with the same
pipeline used for dataset completion, and compare with the original GT.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from completion.build_targets import decide_route
from completion.nusc_utils import (
    PROJECT_ROOT,
    QCS_SRC,
    class_is_vehicle,
    init_cuda,
    load_config,
    load_json,
    load_nusc,
    quat_to_yaw,
    save_json,
    split_scene_tokens,
    wrap_angle,
)
from completion.run_experts import _fuse_target
from experts.ctra import CTRAExpert
from experts.laformer import LAFormerExpert


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _contiguous_runs(states: list[dict]) -> list[list[dict]]:
    if not states:
        return []
    runs = [[states[0]]]
    for state in states[1:]:
        if state["frame_idx"] == runs[-1][-1]["frame_idx"] + 1:
            runs[-1].append(state)
        else:
            runs.append([state])
    return runs


def _gt_state(state: dict) -> dict:
    return {
        "sample_token": state["sample_token"],
        "timestamp": int(state["timestamp"]),
        "translation": [float(v) for v in state["translation"]],
        "yaw": float(state["yaw"]),
        "size": [float(v) for v in state["size"]],
    }


def _class_group(class_name: str) -> str:
    if class_is_vehicle(class_name):
        return "vehicle"
    if class_name == "pedestrian":
        return "pedestrian"
    if class_name in ("motorcycle", "bicycle"):
        return "two_wheeler"
    return "other"


def _type_name(target: dict) -> str:
    return "interpolated" if target.get("gap_type") == "temporary" else "extrapolated"


def _duration_bucket(target: dict) -> str:
    duration = float(target.get("meta", {}).get("duration", 0.0))
    if duration < 2.0:
        return "0-2s"
    if duration < 4.0:
        return "2-4s"
    if duration <= 6.0:
        return "4-6s"
    return ">=6s"


def _motion(target: dict) -> str:
    history = target.get("history", [])
    speeds = []
    for state in history:
        velocity = state.get("velocity", [0.0, 0.0]) or [0.0, 0.0]
        speeds.append(math.hypot(float(velocity[0]), float(velocity[1])))
    speed = sum(speeds) / len(speeds) if speeds else 0.0
    if target.get("gap_type") == "temporary":
        heading = float(target.get("meta", {}).get("heading_change", 0.0))
    elif len(history) >= 2:
        heading = abs(wrap_angle(float(history[-1]["yaw"]) - float(history[0]["yaw"])))
    else:
        heading = 0.0
    if speed < 0.5:
        return "stationary"
    if heading <= 0.2:
        return "straight"
    return "turning"


def _stratum_key(target: dict) -> str:
    return "|".join([
        _type_name(target),
        _class_group(target.get("class_name", "")),
        _duration_bucket(target),
        _motion(target),
    ])


def _build_temporary_target(nusc, samples, obs_tracks, instance_token: str,
                            run: list[dict], start: int, gap: int,
                            history_frames: int, future_frames: int,
                            cfg: dict, max_ego: float) -> dict | None:
    from common.nuscenes_gaps import _add_local, _collect_neighbors, _gap_meta, ego_distance

    history = run[start - history_frames:start]
    future = run[start + gap:start + gap + future_frames]
    missing_states = run[start:start + gap]
    if len(history) != history_frames or len(future) != future_frames or not missing_states:
        return None
    left, right = history[-1], future[0]
    ego = ego_distance(nusc, samples[left["frame_idx"]], left["translation"][:2])
    if ego > max_ego:
        return None

    origin = left["translation"][:2] + [left["yaw"]]
    missing = [
        {"sample_token": s["sample_token"], "timestamp": int(s["timestamp"]),
         "gt_available": False}
        for s in missing_states
    ]
    meta = _gap_meta(history, future, missing, origin)
    meta["ego_distance"] = float(ego)
    return {
        "gap_id": f"{samples[0]['scene_token']}:{instance_token}:"
                  f"{left['frame_idx']}:{right['frame_idx']}:holdout",
        "scene_token": samples[0]["scene_token"],
        "instance_token": instance_token,
        "class_name": left["class_name"],
        "gap_type": "temporary",
        "route": decide_route(meta["duration"], meta["heading_change"],
                              len(history), len(future), len(missing), cfg),
        "history": [_add_local(s, origin) for s in history],
        "future": [_add_local(s, origin) for s in future],
        "missing": missing,
        "gt": [_gt_state(s) for s in missing_states],
        "neighbors": _collect_neighbors(
            obs_tracks, instance_token, origin,
            history[0]["timestamp"], future[-1]["timestamp"]),
        "anchors": {
            "left_translation": [float(v) for v in left["translation"]],
            "right_translation": [float(v) for v in right["translation"]],
            "size": [float(v) for v in left["size"]],
        },
        "meta": meta,
    }


def _build_terminal_target(nusc, samples, obs_tracks, instance_token: str,
                           run: list[dict], suffix: int, history_frames: int,
                           max_ego: float) -> dict | None:
    from common.nuscenes_gaps import _add_local, _collect_neighbors, ego_distance

    history = run[max(0, len(run) - suffix - history_frames):len(run) - suffix]
    missing_states = run[len(run) - suffix:]
    if not history or not missing_states:
        return None
    last = history[-1]
    ego = ego_distance(nusc, samples[last["frame_idx"]], last["translation"][:2])
    if ego > max_ego:
        return None

    origin = last["translation"][:2] + [last["yaw"]]
    missing = [
        {"sample_token": s["sample_token"], "timestamp": int(s["timestamp"]),
         "gt_available": False}
        for s in missing_states
    ]
    duration = (missing_states[-1]["timestamp"] - last["timestamp"]) / 1e6
    displacement = math.hypot(
        missing_states[-1]["translation"][0] - last["translation"][0],
        missing_states[-1]["translation"][1] - last["translation"][1],
    )
    heading_change = abs(wrap_angle(missing_states[-1]["yaw"] - last["yaw"]))
    meta = {
        "duration": float(duration),
        "displacement": float(displacement),
        "heading_change": float(heading_change),
        "num_missing": len(missing),
        "origin": [float(origin[0]), float(origin[1]), float(origin[2])],
        "ego_distance": float(ego),
    }
    return {
        "gap_id": f"{samples[0]['scene_token']}:{instance_token}:"
                  f"{last['frame_idx']}:{suffix}:terminal-holdout",
        "scene_token": samples[0]["scene_token"],
        "instance_token": instance_token,
        "class_name": last["class_name"],
        "gap_type": "terminal",
        "route": "laformer",
        "history": [_add_local(s, origin) for s in history],
        "future": [],
        "missing": missing,
        "gt": [_gt_state(s) for s in missing_states],
        "neighbors": _collect_neighbors(
            obs_tracks, instance_token, origin,
            history[0]["timestamp"], last["timestamp"]),
        "anchors": {
            "left_translation": [float(v) for v in last["translation"]],
            "right_translation": None,
            "size": [float(v) for v in last["size"]],
        },
        "meta": meta,
    }


def _build_targets(nusc, cfg: dict, args) -> list[dict]:
    from common.nuscenes_gaps import NEIGHBOR_CLASSES, build_scene_tracks, scene_samples

    project = cfg.get("project", {})
    classes = list(project.get("classes", []))
    class_set = set(classes)
    history_frames = int(project.get("history_frames", 5))
    future_frames = int(project.get("future_frames", 5))
    terminal_frames = int(project.get("terminal_frames", 6))
    max_ego = float(project.get("max_ego_distance", 50.0))

    scene_map = split_scene_tokens(nusc, cfg)
    scenes = list(scene_map.get(args.split, []))
    rng = random.Random(args.seed)
    rng.shuffle(scenes)

    temporary: list[dict] = []
    terminal: list[dict] = []
    started = time.time()
    for scene_idx, scene_token in enumerate(scenes, 1):
        samples = scene_samples(nusc, scene_token)
        all_tracks = build_scene_tracks(
            nusc, scene_token, sorted(set(NEIGHBOR_CLASSES) | class_set))[1]
        obs_tracks = {
            inst: [s for s in states if int(s.get("num_pts", 0)) > 0]
            for inst, states in all_tracks.items()
        }
        instances = [
            inst for inst, states in obs_tracks.items()
            if states and states[0]["class_name"] in class_set
        ]
        rng.shuffle(instances)

        for instance_token in instances:
            runs = _contiguous_runs(obs_tracks[instance_token])

            if len(temporary) < args.max_temporary:
                candidates = []
                for run in runs:
                    for gap in range(args.min_gap_frames, args.max_gap_frames + 1):
                        for start in range(history_frames,
                                           len(run) - gap - future_frames + 1):
                            candidates.append((run, start, gap))
                rng.shuffle(candidates)
                for run, start, gap in candidates[:args.max_gaps_per_instance]:
                    target = _build_temporary_target(
                        nusc, samples, obs_tracks, instance_token, run, start, gap,
                        history_frames, future_frames, cfg, max_ego)
                    if target is not None:
                        temporary.append(target)
                    if len(temporary) >= args.max_temporary:
                        break

            if len(terminal) < args.max_terminal:
                candidates = []
                for run in runs:
                    for suffix in range(1, min(terminal_frames, len(run) - 1) + 1):
                        candidates.append((run, suffix))
                rng.shuffle(candidates)
                for run, suffix in candidates[:args.max_gaps_per_instance]:
                    target = _build_terminal_target(
                        nusc, samples, obs_tracks, instance_token, run, suffix,
                        history_frames, max_ego)
                    if target is not None:
                        terminal.append(target)
                    if len(terminal) >= args.max_terminal:
                        break

            if len(temporary) >= args.max_temporary and len(terminal) >= args.max_terminal:
                break

        print(f"[holdout] {scene_idx}/{len(scenes)} {nusc.get('scene', scene_token)['name']} "
              f"temporary={len(temporary)} terminal={len(terminal)} "
              f"elapsed={time.time() - started:.0f}s", flush=True)
        if len(temporary) >= args.max_temporary and len(terminal) >= args.max_terminal:
            break

    targets = temporary + terminal
    print(f"[holdout] gaps={len(targets)} temporary={len(temporary)} "
          f"terminal={len(terminal)}", flush=True)
    return targets


def _vectorize(targets_path: Path, targets_map_path: Path, data_root: str,
               cfg: dict, args) -> None:
    from common.maps import vectorize_gaps

    version = cfg.get("project", {}).get("version", "v1.0-trainval")
    vectorize_gaps(
        targets_path, data_root, version, targets_map_path,
        radius=args.map_radius,
        max_lanes=args.max_lanes,
        points_per_lane=args.points_per_lane,
    )


def _run_qcs(targets_map_path: Path, qcs_targets_path: Path,
             qcs_pred_path: Path, ckpt: Path, args) -> dict[str, list[dict]]:
    data = load_json(targets_map_path)
    gaps = [g for g in data.get("gaps", []) if g.get("route") == "qcs"]
    if not gaps:
        print("[holdout] no qcs-route gaps; skip QCStyle", flush=True)
        return {}
    save_json(qcs_targets_path, {"meta": data.get("meta", {}), "gaps": gaps})
    if not ckpt.exists():
        raise SystemExit(f"QCStyle checkpoint not found: {ckpt}")
    cmd = [
        sys.executable, str(QCS_SRC / "infer.py"),
        "--ckpt", str(ckpt),
        "--gaps", str(qcs_targets_path),
        "--out", str(qcs_pred_path),
        "--batch-size", str(args.batch_size),
        "--num-workers", "0",
        "--device", args.device,
    ]
    print(f"[holdout] qcs targets={len(gaps)}; " + " ".join(cmd), flush=True)
    started = time.time()
    subprocess.run(cmd, check=True)
    predictions = load_json(qcs_pred_path).get("predictions", [])
    print(f"[holdout] qcs predictions={len(predictions)} "
          f"boxes={sum(len(p.get('frames', [])) for p in predictions)} "
          f"elapsed={time.time() - started:.1f}s", flush=True)
    return {p["gap_id"]: p.get("frames", []) for p in predictions}


def _fuse(targets: list[dict], qcs_by_gap: dict[str, list[dict]],
          cfg: dict, args) -> list[dict]:
    ctra = CTRAExpert()
    laformer = LAFormerExpert(
        args.laformer_ckpt,
        device=args.device,
        allow_fallback=bool(cfg.get("laformer_allow_ctra_fallback", True)),
    )
    print(f"[holdout] fuse {len(targets)} targets "
          f"(laformer={'on' if laformer.model else 'ctra-fallback'})", flush=True)
    boxes: list[dict] = []
    experts = Counter()
    started = time.time()
    for idx, target in enumerate(targets, 1):
        frames = _fuse_target(
            target, qcs_by_gap.get(target["gap_id"], []), cfg, ctra, laformer)
        boxes.extend(frames)
        for frame in frames:
            experts[frame.get("expert", "unknown")] += 1
        if idx % 200 == 0:
            print(f"[holdout] fuse {idx}/{len(targets)} boxes={len(boxes)} "
                  f"elapsed={time.time() - started:.1f}s", flush=True)
    boxes.sort(key=lambda b: (b["instance_token"], b["timestamp"]))
    save_json(args.boxes, {
        "meta": {
            "targets": len(targets),
            "boxes": len(boxes),
            "experts": dict(sorted(experts.items())),
        },
        "boxes": boxes,
    })
    print(f"[holdout] boxes={len(boxes)} experts={dict(experts)}", flush=True)
    return boxes


_POLYGON = None


def _polygon_cls():
    """Import shapely lazily: loading GEOS before the CUDA init breaks it."""
    global _POLYGON
    if _POLYGON is None:
        from shapely.geometry import Polygon
        _POLYGON = Polygon
    return _POLYGON


def _box_polygon(x: float, y: float, yaw: float, size: list[float]):
    width, length = float(size[0]) / 2.0, float(size[1]) / 2.0
    c, s = math.cos(yaw), math.sin(yaw)
    corners = []
    for dx, dy in ((width, length), (-width, length),
                   (-width, -length), (width, -length)):
        corners.append((x + c * dx - s * dy, y + s * dx + c * dy))
    polygon = _polygon_cls()(corners)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    return polygon if not polygon.is_empty else None


def _bev_iou(px: float, py: float, pyaw: float, psize: list[float],
             gx: float, gy: float, gyaw: float, gsize: list[float]) -> float:
    pred = _box_polygon(px, py, pyaw, psize)
    gt = _box_polygon(gx, gy, gyaw, gsize)
    if pred is None or gt is None:
        return float("nan")
    inter = pred.intersection(gt).area
    union = pred.union(gt).area
    return float(inter / union) if union > 1e-9 else float("nan")


def _aggregate(records: list[dict]) -> dict:
    errors = [r["l2"] for r in records if math.isfinite(r["l2"])]
    ious = [r["iou"] for r in records if math.isfinite(r["iou"])]
    return {
        "frames": len(records),
        "l2_mean": float(np.mean(errors)) if errors else None,
        "l2_p90": float(np.percentile(errors, 90)) if errors else None,
        "iou_mean": float(np.mean(ious)) if ious else None,
        "iou_p10": float(np.percentile(ious, 10)) if ious else None,
        "hit_2m": float(np.mean([e < 2.0 for e in errors])) if errors else None,
        "hit_1m": float(np.mean([e < 1.0 for e in errors])) if errors else None,
    }


def _score(targets: list[dict], boxes: list[dict], actual_targets_path: Path,
           actual_boxes_path: Path) -> dict:
    print(f"[holdout] score start targets={len(targets)} boxes={len(boxes)}", flush=True)
    pred_by_key = {(b["gap_id"], b["sample_token"]): b for b in boxes}

    records = []
    gt_frames = 0
    missing_predictions = 0
    for target in targets:
        for gt in target.get("gt", []):
            gt_frames += 1
            pred = pred_by_key.get((target["gap_id"], gt["sample_token"]))
            if pred is None:
                missing_predictions += 1
                continue
            gx, gy = float(gt["translation"][0]), float(gt["translation"][1])
            gyaw = float(gt["yaw"])
            gsize = [float(v) for v in gt["size"]]
            px, py = float(pred["translation"][0]), float(pred["translation"][1])
            if "yaw" in pred:
                pyaw = float(pred["yaw"])
            elif "rotation" in pred:
                pyaw = quat_to_yaw(pred["rotation"])
            else:
                pyaw = 0.0
            psize = [float(v) for v in pred.get("size", gsize)]
            records.append({
                "l2": math.hypot(px - gx, py - gy),
                "iou": _bev_iou(px, py, pyaw, psize, gx, gy, gyaw, gsize),
                "type": _type_name(target),
                "class": _class_group(target.get("class_name", "")),
                "duration": _duration_bucket(target),
                "motion": _motion(target),
                "expert": pred.get("expert", "unknown"),
                "key": _stratum_key(target),
            })

    report = {
        "overall": _aggregate(records),
        "by_type": {},
        "by_class": {},
        "by_duration": {},
        "by_motion": {},
        "by_expert": {},
        "weighted": None,
        "weights": {},
        "meta": {
            "targets": len(targets),
            "gt_frames": gt_frames,
            "matched_frames": len(records),
            "missing_predictions": missing_predictions,
            "coverage": (len(records) / gt_frames) if gt_frames else None,
        },
    }
    for dim in ("type", "class", "duration", "motion", "expert"):
        grouped = defaultdict(list)
        for record in records:
            grouped[record[dim]].append(record)
        report[f"by_{dim}"] = {
            key: _aggregate(items) for key, items in sorted(grouped.items())
        }

    if not actual_targets_path.exists() or not actual_boxes_path.exists():
        print("[holdout] actual targets/boxes missing; skip distribution weighting",
              flush=True)
        report["weights"] = {"available": False}
        return report

    print("[holdout] loading actual targets/boxes for distribution weighting ...", flush=True)
    actual_targets = load_json(actual_targets_path).get("gaps", [])
    actual_by_gap = {g["gap_id"]: g for g in actual_targets}
    actual_boxes = load_json(actual_boxes_path).get("boxes", [])
    print(f"[holdout] actual targets={len(actual_targets)} boxes={len(actual_boxes)}",
          flush=True)
    counts: Counter = Counter()
    for box in actual_boxes:
        target = actual_by_gap.get(box.get("gap_id"))
        if target is not None:
            counts[_stratum_key(target)] += 1
    total = sum(counts.values())
    if total == 0:
        report["weights"] = {"available": False}
        return report

    grouped = defaultdict(list)
    for record in records:
        grouped[record["key"]].append(record)
    weighted = {}
    covered = 0.0
    used = 0
    for key, items in grouped.items():
        weight = counts.get(key, 0) / total
        if weight <= 0:
            continue
        metrics = _aggregate(items)
        used += 1
        covered += weight
        for name in ("l2_mean", "l2_p90", "iou_mean", "iou_p10", "hit_2m", "hit_1m"):
            value = metrics.get(name)
            if value is not None:
                weighted[name] = weighted.get(name, 0.0) + weight * value
    if covered > 0:
        for name in list(weighted):
            weighted[name] /= covered
    report["weighted"] = weighted if covered > 0 else None
    report["weights"] = {
        "available": True,
        "actual_boxes": total,
        "holdout_strata_used": used,
        "covered_weight": covered,
    }
    return report


def _write_csv(path: Path, report: dict) -> None:
    rows = [("overall", "all", report["overall"])]
    if report.get("weighted"):
        rows.append(("weighted", "actual-distribution", report["weighted"]))
    for dim in ("type", "class", "duration", "motion", "expert"):
        for key, metrics in report.get(f"by_{dim}", {}).items():
            rows.append((dim, key, metrics))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([
            "group", "key", "frames", "l2_mean", "l2_p90",
            "iou_mean", "iou_p10", "hit_2m", "hit_1m",
        ])
        for group, key, metrics in rows:
            writer.writerow([
                group, key, metrics.get("frames", ""),
                metrics.get("l2_mean", ""), metrics.get("l2_p90", ""),
                metrics.get("iou_mean", ""), metrics.get("iou_p10", ""),
                metrics.get("hit_2m", ""), metrics.get("hit_1m", ""),
            ])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/completion.yaml")
    p.add_argument("--data-root", default=None)
    p.add_argument("--split", default="val", choices=["train", "val"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-temporary", type=int, default=1000)
    p.add_argument("--max-terminal", type=int, default=1000)
    p.add_argument("--max-gaps-per-instance", type=int, default=2)
    p.add_argument("--min-gap-frames", type=int, default=2)
    p.add_argument("--max-gap-frames", type=int, default=12)
    p.add_argument("--targets-out", default="outputs/holdout/holdout_targets.json")
    p.add_argument("--targets-map", default="outputs/holdout/holdout_targets_map.json")
    p.add_argument("--qcs-targets", default="outputs/holdout/holdout_qcs_targets.json")
    p.add_argument("--qcs-pred", default="outputs/holdout/holdout_qcs_pred.json")
    p.add_argument("--boxes", default="outputs/holdout/holdout_boxes.json")
    p.add_argument("--out", default="outputs/holdout/holdout_report.json")
    p.add_argument("--csv", default="outputs/holdout/holdout_report.csv")
    p.add_argument("--actual-targets", default="outputs/work/completion_targets.json")
    p.add_argument("--actual-boxes", default="outputs/work/completed_boxes.json")
    p.add_argument("--qcs-ckpt", default=None)
    p.add_argument("--laformer-ckpt", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--map-radius", type=float, default=60.0)
    p.add_argument("--max-lanes", type=int, default=24)
    p.add_argument("--points-per-lane", type=int, default=20)
    p.add_argument("--max-ego-distance", type=float, default=None)
    p.add_argument("--ctra-only-temporary", action="store_true",
                   help="force all temporary gaps to CTRA (BeyondSight interpolation protocol)")
    p.add_argument("--skip-qcs", action="store_true")
    args = p.parse_args()

    cfg = load_config(_resolve(args.config))
    if args.max_ego_distance is not None:
        cfg.setdefault("project", {})["max_ego_distance"] = args.max_ego_distance
    paths = cfg.get("paths", {})
    args.qcs_ckpt = _resolve(args.qcs_ckpt or paths.get(
        "qcs_ckpt", "experts/qcs_style/outputs/checkpoints/qcs_multiclass_final/best.pt"))
    args.laformer_ckpt = _resolve(args.laformer_ckpt or paths.get(
        "laformer_ckpt", "experts/laformer/outputs/best.pt"))
    args.boxes = _resolve(args.boxes)
    targets_out = _resolve(args.targets_out)
    targets_map = _resolve(args.targets_map)
    qcs_targets = _resolve(args.qcs_targets)
    qcs_pred = _resolve(args.qcs_pred)
    out_path = _resolve(args.out)
    csv_path = _resolve(args.csv)
    actual_targets = _resolve(args.actual_targets)
    actual_boxes = _resolve(args.actual_boxes)

    init_cuda(args.device, tag="holdout")

    print("[holdout] loading nuScenes ...", flush=True)
    nusc = load_nusc(cfg, args.data_root)
    targets = _build_targets(nusc, cfg, args)
    if not targets:
        raise SystemExit("no holdout targets built")
    if args.ctra_only_temporary:
        for target in targets:
            if target["gap_type"] == "temporary":
                target["route"] = "ctra"
    targets_out.parent.mkdir(parents=True, exist_ok=True)
    save_json(targets_out, {
        "meta": {
            "split": args.split,
            "seed": args.seed,
            "temporary": sum(t["gap_type"] == "temporary" for t in targets),
            "terminal": sum(t["gap_type"] == "terminal" for t in targets),
        },
        "gaps": targets,
    })
    print(f"[holdout] wrote {targets_out}", flush=True)

    _vectorize(targets_out, targets_map, args.data_root or cfg.get("data_root") or "/data2/nuscenes",
               cfg, args)
    targets_with_map = load_json(targets_map).get("gaps", [])
    if not targets_with_map:
        raise SystemExit(f"no gaps in {targets_map}")

    if args.skip_qcs:
        print("[holdout] --skip-qcs: qcs-route gaps fall back to CTRA", flush=True)
        qcs_by_gap = {}
    else:
        qcs_by_gap = _run_qcs(targets_map, qcs_targets, qcs_pred, args.qcs_ckpt, args)

    boxes = _fuse(targets_with_map, qcs_by_gap, cfg, args)
    report = _score(targets_with_map, boxes, actual_targets, actual_boxes)
    report["meta"].update({
        "split": args.split,
        "seed": args.seed,
        "skip_qcs": bool(args.skip_qcs),
        "ctra_only_temporary": bool(args.ctra_only_temporary),
        "qcs_ckpt": str(args.qcs_ckpt),
        "laformer_ckpt": str(args.laformer_ckpt),
        "targets_file": str(targets_out),
        "boxes_file": str(args.boxes),
    })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_json(out_path, report)
    _write_csv(csv_path, report)
    print(json.dumps({
        "overall": report["overall"],
        "weighted": report["weighted"],
        "meta": report["meta"],
    }, ensure_ascii=False, indent=2), flush=True)
    print(f"[holdout] wrote {out_path} and {csv_path}", flush=True)


if __name__ == "__main__":
    main()
