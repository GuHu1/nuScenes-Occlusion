"""Gap-completion evaluation utilities.

Primary quantitative evaluation is pseudo-occlusion reconstruction: the GT of
the hidden middle frames is known.  For real gaps without GT we only report
continuity / physical-validity / optional downstream metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from shapely.geometry import Polygon
    _HAS_SHAPELY = True
except Exception:  # pragma: no cover
    _HAS_SHAPELY = False


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_rotation(q: Sequence[float]) -> float:
    from pyquaternion import Quaternion
    return float(Quaternion(q).yaw_pitch_roll[0])


def load_json(path: str | Path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _pred_index(pred: dict) -> Dict[str, Dict[str, dict]]:
    """Return gap_id -> sample_token -> prediction."""
    out: Dict[str, Dict[str, dict]] = defaultdict(dict)
    preds = pred.get("predictions", pred.get("gaps", []))
    if isinstance(preds, dict):
        for gap_id, frames in preds.items():
            for f in frames:
                out[gap_id][f["sample_token"]] = f
    else:
        for rec in preds:
            gap_id = rec["gap_id"]
            for f in rec.get("frames", rec.get("missing", [])):
                out[gap_id][f["sample_token"]] = f
    return out


def _box_poly(x: float, y: float, yaw: float, size: Sequence[float]) -> Optional[Polygon]:
    if not _HAS_SHAPELY:
        return None
    w, l = float(size[0]) / 2.0, float(size[1]) / 2.0
    c, s = math.cos(yaw), math.sin(yaw)
    corners = []
    for dx, dy in ((w, l), (-w, l), (-w, -l), (w, -l)):
        corners.append((x + c * dx - s * dy, y + s * dx + c * dy))
    return Polygon(corners)


def bev_iou(pred_xy, pred_yaw, gt_xy, gt_yaw, size) -> float:
    p = _box_poly(pred_xy[0], pred_xy[1], pred_yaw, size)
    g = _box_poly(gt_xy[0], gt_xy[1], gt_yaw, size)
    if p is None or g is None or not p.is_valid or not g.is_valid:
        return float("nan")
    inter = p.intersection(g).area
    union = p.union(g).area
    return float(inter / union) if union > 1e-9 else float("nan")


def _xy(frame: dict):
    t = frame.get("translation", frame.get("local_translation"))
    return float(t[0]), float(t[1])


def _yaw(frame: dict) -> float:
    if "yaw" in frame:
        return float(frame["yaw"])
    if "rotation" in frame:
        return yaw_from_rotation(frame["rotation"])
    return float(frame.get("local_yaw", 0.0))


def _frame_l2(pred: dict, gt: dict) -> float:
    px, py = _xy(pred)
    gx, gy = _xy(gt)
    return float(math.hypot(px - gx, py - gy))


def _frame_yaw_err(pred: dict, gt: dict) -> float:
    return abs(wrap_angle(_yaw(pred) - _yaw(gt)))


def _duration_bucket(d: float) -> str:
    if d < 3.0:
        return "<3s"
    if d < 5.0:
        return "3-5s"
    return ">5s"


def _ego_bucket(d: float) -> str:
    if d < 20.0:
        return "0-20m"
    if d < 35.0:
        return "20-35m"
    return "35-50m"


def _maneuver_bucket(heading_change: float) -> str:
    if heading_change < 0.2618:  # 15 deg
        return "straight"
    if heading_change < 0.7854:  # 45 deg
        return "turn"
    return "sharp"


def _gap_map_points(gap: dict) -> Optional[np.ndarray]:
    points = []
    for lane in gap.get("map_polylines", []):
        arr = np.asarray(lane.get("points", []), dtype=np.float32)
        mask = np.asarray(lane.get("mask", []), dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] >= 2 and mask.size == arr.shape[0]:
            sel = arr[mask > 0.5, :2]
            if sel.size:
                points.append(sel)
    return np.concatenate(points, axis=0) if points else None


def _aggregate(rows: List[dict], key: str, value: str) -> dict:
    vals = [r[value] for r in rows if r.get(value) is not None and not math.isnan(r[value])]
    if not vals:
        return {"count": 0}
    return {
        "count": len(vals),
        "mean": float(np.mean(vals)),
        "p90": float(np.percentile(vals, 90)),
        "max": float(np.max(vals)),
    }


def evaluate(pred_path: str | Path, gaps_path: str | Path, out_json: str | Path, out_csv: str | Path,
             max_speed: float = 50.0, max_accel: float = 20.0) -> dict:
    pred = _pred_index(load_json(pred_path))
    gaps = load_json(gaps_path)["gaps"]
    if gaps and not any(g.get("map_polylines") for g in gaps):
        print("[warn] GT has no map_polylines; map_dist_mean will be empty", flush=True)
    per_gap = []
    all_l2, all_yaw, all_iou = [], [], []

    for gap in gaps:
        gap_id = gap["gap_id"]
        pmap = pred.get(gap_id, {})
        l2s, yaws, ious, map_ds, gt_map_ds = [], [], [], [], []
        map_pts = _gap_map_points(gap)
        origin = gap.get("meta", {}).get("origin")
        gt_frames = [m for m in gap.get("missing", []) if "translation" in m]
        for gt in gt_frames:
            p = pmap.get(gt["sample_token"])
            if p is None:
                continue
            l2s.append(_frame_l2(p, gt))
            yaws.append(_frame_yaw_err(p, gt))
            ious.append(bev_iou(_xy(p), _yaw(p), _xy(gt), _yaw(gt), gt.get("size", [1.0, 1.0, 1.0])))
            if map_pts is not None and origin is not None:
                ox, oy, oyaw = origin
                c, s = math.cos(oyaw), math.sin(oyaw)
                px, py = _xy(p)
                lx = c * (px - ox) + s * (py - oy)
                ly = -s * (px - ox) + c * (py - oy)
                map_ds.append(float(np.linalg.norm(
                    map_pts - np.array([lx, ly], dtype=np.float32), axis=1).min()))
                gx, gy = _xy(gt)
                glx = c * (gx - ox) + s * (gy - oy)
                gly = -s * (gx - ox) + c * (gy - oy)
                gt_map_ds.append(float(np.linalg.norm(
                    map_pts - np.array([glx, gly], dtype=np.float32), axis=1).min()))
        all_l2.extend(l2s)
        all_yaw.extend(yaws)
        all_iou.extend([v for v in ious if not math.isnan(v)])

        # Boundary continuity: extrapolate the anchor to the prediction time
        # with its GT velocity, then compare at the same timestamp.
        cont = {}
        pred_seq = [pmap[m["sample_token"]] for m in gap.get("missing", [])
                    if m["sample_token"] in pmap]
        if gap.get("history") and pred_seq:
            left = gap["history"][-1]
            first_pred = pred_seq[0]
            dt = (first_pred.get("timestamp", left["timestamp"]) - left["timestamp"]) / 1e6
            vx, vy = left.get("velocity", [0.0, 0.0])
            lx, ly = _xy(left)
            ex, ey = lx + vx * dt, ly + vy * dt
            px, py = _xy(first_pred)
            cont["left_boundary_l2"] = float(math.hypot(px - ex, py - ey))
            cont["left_boundary_yaw"] = abs(wrap_angle(_yaw(first_pred) - _yaw(left)))
            if len(pred_seq) >= 2:
                p0, p1 = pred_seq[0], pred_seq[1]
                ddt = (p1.get("timestamp", p0["timestamp"]) - p0.get("timestamp", left["timestamp"])) / 1e6
                if ddt > 0:
                    x0, y0 = _xy(p0)
                    x1, y1 = _xy(p1)
                    cont["left_vel_err"] = float(math.hypot((x1 - x0) / ddt - vx, (y1 - y0) / ddt - vy))
        if gap.get("future") and pred_seq:
            right = gap["future"][0]
            last_pred = pred_seq[-1]
            dt = (right["timestamp"] - last_pred.get("timestamp", right["timestamp"])) / 1e6
            vx, vy = right.get("velocity", [0.0, 0.0])
            rx, ry = _xy(right)
            ex, ey = rx - vx * dt, ry - vy * dt
            px, py = _xy(last_pred)
            cont["right_boundary_l2"] = float(math.hypot(px - ex, py - ey))
            cont["right_boundary_yaw"] = abs(wrap_angle(_yaw(last_pred) - _yaw(right)))
            if len(pred_seq) >= 2:
                p0, p1 = pred_seq[-2], pred_seq[-1]
                ddt = (p1.get("timestamp", p0["timestamp"]) - p0.get("timestamp", right["timestamp"])) / 1e6
                if ddt > 0:
                    x0, y0 = _xy(p0)
                    x1, y1 = _xy(p1)
                    cont["right_vel_err"] = float(math.hypot((x1 - x0) / ddt - vx, (y1 - y0) / ddt - vy))

        # Physical validity on the completed sequence.
        seq = list(gap.get("history", [])[-1:]) + [pmap[m["sample_token"]] for m in gap.get("missing", [])
                                                  if m["sample_token"] in pmap] + list(gap.get("future", [])[:1])
        speeds, accels = [], []
        for a, b in zip(seq[:-1], seq[1:]):
            dt = (b["timestamp"] - a["timestamp"]) / 1e6 if "timestamp" in a and "timestamp" in b else 0.5
            if dt <= 0:
                continue
            ax, ay = _xy(a)
            bx, by = _xy(b)
            speeds.append(math.hypot(bx - ax, by - ay) / dt)
            if len(speeds) >= 2:
                accels.append(abs(speeds[-1] - speeds[-2]) / dt)
        speed_viol = sum(1 for v in speeds if v > max_speed)
        accel_viol = sum(1 for a in accels if a > max_accel)

        per_gap.append({
            "gap_id": gap_id,
            "scene_token": gap.get("scene_token"),
            "instance_token": gap.get("instance_token"),
            "class_name": gap.get("class_name"),
            "gap_type": gap.get("gap_type"),
            "duration": gap.get("meta", {}).get("duration", 0.0),
            "duration_bucket": _duration_bucket(gap.get("meta", {}).get("duration", 0.0)),
            "ego_distance": gap.get("meta", {}).get("ego_distance"),
            "ego_bucket": _ego_bucket(gap["meta"]["ego_distance"])
            if gap.get("meta", {}).get("ego_distance") is not None else "unknown",
            "maneuver": _maneuver_bucket(gap.get("meta", {}).get("heading_change", 0.0)),
            "num_gt": len(gt_frames),
            "num_pred": len(pmap),
            "l2_mean": float(np.mean(l2s)) if l2s else None,
            "l2_p90": float(np.percentile(l2s, 90)) if l2s else None,
            "l2_max": float(np.max(l2s)) if l2s else None,
            "l2_final": l2s[-1] if l2s else None,
            "yaw_mae": float(np.mean(yaws)) if yaws else None,
            "bev_iou": float(np.mean([v for v in ious if not math.isnan(v)])) if any(
                not math.isnan(v) for v in ious) else None,
            "map_dist_mean": float(np.mean(map_ds)) if map_ds else None,
            "gt_map_dist_mean": float(np.mean(gt_map_ds)) if gt_map_ds else None,
            # Backward-compatible names now hold boundary-aligned errors.
            "left_l2": cont.get("left_boundary_l2"),
            "right_l2": cont.get("right_boundary_l2"),
            "left_yaw": cont.get("left_boundary_yaw"),
            "right_yaw": cont.get("right_boundary_yaw"),
            "left_boundary_l2": cont.get("left_boundary_l2"),
            "right_boundary_l2": cont.get("right_boundary_l2"),
            "left_boundary_yaw": cont.get("left_boundary_yaw"),
            "right_boundary_yaw": cont.get("right_boundary_yaw"),
            "left_vel_err": cont.get("left_vel_err"),
            "right_vel_err": cont.get("right_vel_err"),
            "speed_violations": speed_viol,
            "accel_violations": accel_viol,
        })

    def agg(rows):
        return {
            "num_gaps": len(rows),
            "l2_mean": _aggregate(rows, "", "l2_mean"),
            "l2_final": _aggregate(rows, "", "l2_final"),
            "yaw_mae": _aggregate(rows, "", "yaw_mae"),
            "bev_iou": _aggregate(rows, "", "bev_iou"),
            "map_dist_mean": _aggregate(rows, "", "map_dist_mean"),
            "gt_map_dist_mean": _aggregate(rows, "", "gt_map_dist_mean"),
            "left_l2": _aggregate(rows, "", "left_l2"),
            "right_l2": _aggregate(rows, "", "right_l2"),
            "left_boundary_l2": _aggregate(rows, "", "left_boundary_l2"),
            "right_boundary_l2": _aggregate(rows, "", "right_boundary_l2"),
            "left_boundary_yaw": _aggregate(rows, "", "left_boundary_yaw"),
            "right_boundary_yaw": _aggregate(rows, "", "right_boundary_yaw"),
            "left_vel_err": _aggregate(rows, "", "left_vel_err"),
            "right_vel_err": _aggregate(rows, "", "right_vel_err"),
            "speed_violations": int(sum(r["speed_violations"] for r in rows)),
            "accel_violations": int(sum(r["accel_violations"] for r in rows)),
        }

    by_class = {k: agg([r for r in per_gap if r["class_name"] == k])
                for k in sorted({r["class_name"] for r in per_gap})}
    class_l2 = [v["l2_mean"]["mean"] for v in by_class.values()
                if "mean" in v.get("l2_mean", {})]
    result = {
        "overall": agg(per_gap),
        "by_class": by_class,
        "macro": {
            "num_classes": len(class_l2),
            "l2_mean": float(np.mean(class_l2)) if class_l2 else None,
        },
        "by_duration": {k: agg([r for r in per_gap if r["duration_bucket"] == k])
                        for k in ["<3s", "3-5s", ">5s"]},
        "by_ego_distance": {k: agg([r for r in per_gap if r["ego_bucket"] == k])
                            for k in ["0-20m", "20-35m", "35-50m"]},
        "by_maneuver": {k: agg([r for r in per_gap if r["maneuver"] == k])
                        for k in ["straight", "turn", "sharp"]},
        "by_gap_type": {k: agg([r for r in per_gap if r["gap_type"] == k])
                        for k in sorted({r["gap_type"] for r in per_gap})},
        "per_gap": per_gap,
    }

    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=0, ensure_ascii=False)

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if per_gap:
        keys = list(per_gap[0].keys())
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
            writer.writeheader()
            writer.writerows(per_gap)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True)
    p.add_argument("--gt", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-csv", required=True)
    p.add_argument("--max-speed", type=float, default=50.0)
    p.add_argument("--max-accel", type=float, default=20.0)
    args = p.parse_args()
    res = evaluate(args.pred, args.gt, args.out_json, args.out_csv, args.max_speed, args.max_accel)
    print(json.dumps(res["overall"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
