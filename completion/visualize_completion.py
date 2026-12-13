#!/usr/bin/env python3
"""Visualize original vs completed annotations in 6 cameras and BEV."""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon
from nuscenes.utils.data_classes import Box
from nuscenes.utils.geometry_utils import view_points
from pyquaternion import Quaternion

from completion.nusc_utils import PROJECT_ROOT, load_config, load_json, load_nusc

CAMERAS = [
    "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT",
]
BOX_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]
GT_COLOR = "#00b050"
ZERO_COLOR = "#1e88e5"
NEW_COLOR = "#ff6d00"
GT_FILL = (0.0, 0.69, 0.31, 0.05)
ZERO_FILL = (0.12, 0.53, 0.90, 0.08)
NEW_FILL = (1.0, 0.43, 0.0, 0.22)
GT_FILL_CAM = (0.0, 0.69, 0.31, 0.05)
ZERO_FILL_CAM = (0.12, 0.53, 0.90, 0.10)
NEW_FILL_CAM = (1.0, 0.43, 0.0, 0.20)

CATEGORY_SHORT = {
    "vehicle.car": "car",
    "vehicle.truck": "truck",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.trailer": "trailer",
    "vehicle.construction": "construction",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.bicycle": "bicycle",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "human.pedestrian.personal_mobility": "pedestrian",
    "human.pedestrian.stroller": "pedestrian",
    "human.pedestrian.wheelchair": "pedestrian",
    "movable_object.trafficcone": "traffic_cone",
    "movable_object.barrier": "barrier",
}


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _class_of(nusc, ann: dict, cache: dict[str, str]) -> str:
    instance_token = ann["instance_token"]
    if instance_token not in cache:
        try:
            category_token = nusc.get("instance", instance_token)["category_token"]
            name = nusc.get("category", category_token)["name"]
            cache[instance_token] = CATEGORY_SHORT.get(name, name.split(".")[-1])
        except Exception:
            cache[instance_token] = "obj"
    return cache[instance_token]


def _is_zero_point(ann: dict) -> bool:
    return int(ann.get("num_lidar_pts", 0)) + int(ann.get("num_radar_pts", 0)) == 0


def _ann_to_box(ann: dict) -> Box:
    return Box(
        np.asarray(ann["translation"], dtype=float),
        np.asarray(ann["size"], dtype=float),
        Quaternion(ann["rotation"]),
    )


def _annotations_by_sample(annotations: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for ann in annotations:
        out[ann["sample_token"]].append(ann)
    return out


def _boxes_by_sample(boxes: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for box in boxes:
        out[box["sample_token"]].append(box)
    return out


def _scene_samples(nusc, scene: dict) -> list[str]:
    tokens = []
    cur = scene["first_sample_token"]
    while cur:
        tokens.append(cur)
        cur = nusc.get("sample", cur)["next"]
    return tokens


def _scene_frame_indices(nusc, scene: dict) -> dict[str, int]:
    """1-based absolute frame index of every sample within its scene."""
    return {token: i for i, token in enumerate(_scene_samples(nusc, scene), start=1)}


def _convex_hull(points: np.ndarray) -> np.ndarray:
    if len(points) < 3:
        return points
    pts = sorted({tuple(p) for p in np.round(points, 3)})
    if len(pts) < 3:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def _print_candidates(nusc, boxes_by_sample, args) -> None:
    scene_filter = None
    if args.scene:
        scene = next((s for s in nusc.scene
                      if args.scene in (s["name"], s["token"])), None)
        if scene is None:
            raise SystemExit(f"unknown scene: {args.scene}")
        scene_filter = scene["token"]

    rows = []
    for sample_token, items in boxes_by_sample.items():
        if not items:
            continue
        sample = nusc.get("sample", sample_token)
        if scene_filter and sample["scene_token"] != scene_filter:
            continue
        scene = nusc.get("scene", sample["scene_token"])
        rows.append((len(items), scene["name"], scene["token"], sample_token))

    rows.sort(key=lambda r: (-r[0], r[1], r[3]))
    print("completed  scene            scene_token                       sample_token")
    for count, scene_name, scene_token, sample_token in rows[:max(1, args.list_limit)]:
        print(f"{count:>9}  {scene_name:<15}  {scene_token}  {sample_token}")
    print(f"total: {len(rows)}")
    print("usage: bash scripts/15_visualize.sh --sample <sample_token>")
    print("       bash scripts/15_visualize.sh --scene <scene_name>")


def _candidate_samples(nusc, boxes_by_sample, merged_by_sample, args) -> list[str]:
    if args.sample:
        if args.sample not in merged_by_sample:
            raise SystemExit(f"sample not in merged annotations: {args.sample}")
        return [args.sample]

    if args.scene:
        scene = next((s for s in nusc.scene
                      if args.scene in (s["name"], s["token"])), None)
        if scene is None:
            raise SystemExit(f"unknown scene: {args.scene}")
        pool = [t for t in _scene_samples(nusc, scene) if boxes_by_sample.get(t)]
    else:
        pool = [t for t, items in boxes_by_sample.items() if items]

    if not pool:
        raise SystemExit(
            "No completed boxes found. Run scripts/12_run_experts.sh and "
            "scripts/13_merge_annotations.sh first.")

    if args.all:
        ordered = sorted(pool, key=lambda t: nusc.get("sample", t)["timestamp"])
        return ordered[::max(1, args.stride)]

    ranked = sorted(pool, key=lambda t: len(boxes_by_sample[t]), reverse=True)
    picked: list[str] = []
    seen_gaps: set[str] = set()
    for sample_token in ranked:
        gaps = {b["gap_id"] for b in boxes_by_sample[sample_token] if b.get("gap_id")}
        if gaps and gaps.issubset(seen_gaps):
            continue
        picked.append(sample_token)
        seen_gaps |= gaps
        if len(picked) >= max(1, args.max_samples):
            break
    return picked[::max(1, args.stride)]


def _draw_camera(ax, nusc, sample: dict, cam: str, anns: list[dict],
                 original_tokens: set[str], class_cache: dict[str, str],
                 max_distance: float, labels: bool) -> None:
    sd_token = sample["data"].get(cam)
    if not sd_token:
        ax.set_title(cam.replace("CAM_", ""), fontsize=8)
        ax.axis("off")
        return

    sd = nusc.get("sample_data", sd_token)
    img = plt.imread(nusc.get_sample_data_path(sd_token))
    h, w = img.shape[:2]
    ax.imshow(img)

    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    ego = nusc.get("ego_pose", sd["ego_pose_token"])
    intrinsic = np.asarray(cs["camera_intrinsic"], dtype=float)
    ego_t = np.asarray(ego["translation"], dtype=float)
    ego_q = Quaternion(ego["rotation"])
    cs_t = np.asarray(cs["translation"], dtype=float)
    cs_q = Quaternion(cs["rotation"])

    for ann in sorted(anns, key=lambda a: a["token"] not in original_tokens):
        box = _ann_to_box(ann)
        if np.linalg.norm(box.center[:2] - ego_t[:2]) > max_distance:
            continue

        cam_box = Box(
            np.array(box.center, dtype=float, copy=True),
            np.array(box.wlh, dtype=float, copy=True),
            Quaternion(box.orientation.elements),
        )
        cam_box.translate(-ego_t)
        cam_box.rotate(ego_q.inverse)
        cam_box.translate(-cs_t)
        cam_box.rotate(cs_q.inverse)

        corners = cam_box.corners()
        depths = corners[2]
        proj = view_points(corners, intrinsic, normalize=False)
        denom = np.where(np.abs(proj[2]) < 1e-6, 1e-6, proj[2])
        xy = proj[:2] / denom
        valid = (
            (depths > 0.1)
            & (xy[0] >= 0) & (xy[0] < w)
            & (xy[1] >= 0) & (xy[1] < h)
        )
        if not valid.any():
            continue

        completed = ann["token"] not in original_tokens
        zero = (not completed) and _is_zero_point(ann)
        if completed:
            color, fill, lw = NEW_COLOR, NEW_FILL_CAM, 1.3
        elif zero:
            color, fill, lw = ZERO_COLOR, ZERO_FILL_CAM, 1.0
        else:
            color, fill, lw = GT_COLOR, GT_FILL_CAM, 0.7
        pts = xy[:, valid].T
        hull = _convex_hull(pts)
        if len(hull) >= 3:
            ax.add_patch(Polygon(
                hull, closed=True, facecolor=fill,
                edgecolor="none", zorder=2,
            ))
        for i, j in BOX_EDGES:
            if depths[i] <= 0.1 or depths[j] <= 0.1:
                continue
            ax.plot(
                [xy[0, i], xy[0, j]], [xy[1, i], xy[1, j]],
                color=color, linewidth=lw, alpha=0.95, zorder=3,
            )
        if completed or zero:
            cx, cy = hull.mean(axis=0) if len(hull) else (np.mean(pts[:, 0]), np.mean(pts[:, 1]))
            ax.plot([cx], [cy], marker="o", color=color,
                    markersize=2.0 if completed else 1.5, zorder=4)
            if completed and labels:
                label = f"{_class_of(nusc, ann, class_cache)}*"
                x0 = float(np.min(xy[0][valid]))
                y0 = float(np.min(xy[1][valid]))
                ax.text(
                    x0, max(y0 - 4.0, 6.0), label, color=color, fontsize=5,
                    va="bottom", zorder=4,
                    bbox=dict(facecolor="black", alpha=0.35, edgecolor="none", pad=0.4),
                )

    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    ax.set_title(cam.replace("CAM_", ""), fontsize=8)


def _draw_bev(ax, nusc, sample: dict, anns: list[dict],
              original_tokens: set[str], class_cache: dict[str, str],
              range_m: float, labels: bool) -> None:
    sd_token = sample["data"].get("LIDAR_TOP") or sample["data"].get("CAM_FRONT")
    if not sd_token:
        ax.axis("off")
        return
    sd = nusc.get("sample_data", sd_token)
    ego = nusc.get("ego_pose", sd["ego_pose_token"])
    ego_t = np.asarray(ego["translation"], dtype=float)
    ego_q = Quaternion(ego["rotation"])

    ax.set_aspect("equal")
    ax.grid(True, color="0.93", linewidth=0.4)
    ax.axhline(0.0, color="0.85", linewidth=0.5)
    ax.axvline(0.0, color="0.85", linewidth=0.5)
    ax.add_patch(Circle((0.0, 0.0), range_m, fill=False, color="0.85", linewidth=0.6))
    for radius in (10, 20, 30, 40):
        if radius < range_m:
            ax.add_patch(Circle((0.0, 0.0), radius, fill=False,
                                color="0.9", linewidth=0.4))

    for ann in sorted(anns, key=lambda a: a["token"] not in original_tokens):
        box = _ann_to_box(ann)
        box.translate(-ego_t)
        box.rotate(ego_q.inverse)
        cx, cy = float(box.center[0]), float(box.center[1])
        if math.hypot(cx, cy) > range_m:
            continue

        yaw = float(box.orientation.yaw_pitch_roll[0])
        width, length = float(box.wlh[0]), float(box.wlh[1])
        local = np.array([
            [length / 2.0, width / 2.0],
            [length / 2.0, -width / 2.0],
            [-length / 2.0, -width / 2.0],
            [-length / 2.0, width / 2.0],
        ])
        rot = np.array([
            [math.cos(yaw), -math.sin(yaw)],
            [math.sin(yaw), math.cos(yaw)],
        ])
        pts = local @ rot.T + np.array([cx, cy])

        completed = ann["token"] not in original_tokens
        zero = (not completed) and _is_zero_point(ann)
        if completed:
            face, edge, lw, z = NEW_FILL, NEW_COLOR, 1.6, 3
        elif zero:
            face, edge, lw, z = ZERO_FILL, ZERO_COLOR, 1.0, 2
        else:
            face, edge, lw, z = GT_FILL, GT_COLOR, 0.8, 2
        ax.add_patch(Polygon(
            pts, closed=True,
            facecolor=face, edgecolor=edge,
            linewidth=lw, zorder=z,
        ))
        if completed and labels:
            ax.text(
                cx, cy, f"{_class_of(nusc, ann, class_cache)}*",
                color=NEW_COLOR, fontsize=6, ha="center", va="center", zorder=4,
            )

    ax.plot(0.0, 0.0, "o", color="white", markeredgecolor="black",
            markersize=6, zorder=5)
    ax.arrow(0.0, 0.0, 4.0, 0.0, width=0.5, head_width=1.6, head_length=1.2,
             color="black", length_includes_head=True, zorder=5)
    ax.set_xlim(-range_m, range_m)
    ax.set_ylim(-range_m, range_m)
    ax.set_xlabel("x (m, ego)", fontsize=7)
    ax.set_ylabel("y (m, ego)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_title("BEV (ego frame)", fontsize=9)


def _add_legend(fig) -> None:
    handles = [
        Line2D([0], [0], color=GT_COLOR, linewidth=2.0, label="original"),
        Line2D([0], [0], color=ZERO_COLOR, linewidth=2.0, label="zero-point original"),
        Line2D([0], [0], color=NEW_COLOR, linewidth=3.0, label="completed (*)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=3, frameon=False, fontsize=9)


def _title(nusc, sample: dict, n_gt: int, n_zero: int, n_new: int) -> str:
    scene = nusc.get("scene", sample["scene_token"])
    return (f"{scene['name']} | {sample['token'][:10]} | "
            f"original {n_gt} (zero-point {n_zero}) | completed {n_new}")


def _render_sample(nusc, sample_token: str, anns: list[dict],
                   original_tokens: set[str], class_cache: dict[str, str],
                   out_root: Path, args, frame_idx: int) -> None:
    sample = nusc.get("sample", sample_token)
    scene = nusc.get("scene", sample["scene_token"])
    n_new = sum(a["token"] not in original_tokens for a in anns)
    n_zero = sum(a["token"] in original_tokens and _is_zero_point(a) for a in anns)
    n_gt = len(anns) - n_new
    title = _title(nusc, sample, n_gt, n_zero, n_new)
    out_dir = out_root / scene["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{frame_idx:04d}_{sample_token}"
    draw_anns = [
        a for a in anns
        if not (args.hide_original and a["token"] in original_tokens)
    ]

    if not args.overview_only:
        fig, axes = plt.subplots(2, 3, figsize=(18, 7.5), dpi=args.dpi)
        for ax, cam in zip(axes.flat, CAMERAS):
            _draw_camera(ax, nusc, sample, cam, draw_anns, original_tokens,
                         class_cache, args.camera_range, args.labels)
        fig.suptitle(title, fontsize=12)
        fig.subplots_adjust(top=0.92, bottom=0.08, left=0.01, right=0.99,
                            wspace=0.02, hspace=0.08)
        _add_legend(fig)
        cam_path = out_dir / f"{stem}_cameras.png"
        fig.savefig(cam_path, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 9), dpi=args.dpi)
        _draw_bev(ax, nusc, sample, draw_anns, original_tokens, class_cache,
                  args.bev_range, args.labels)
        fig.suptitle(title, fontsize=11)
        fig.subplots_adjust(top=0.94, bottom=0.10, left=0.10, right=0.98)
        _add_legend(fig)
        bev_path = out_dir / f"{stem}_bev.png"
        fig.savefig(bev_path, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)

    fig = plt.figure(figsize=(24, 9), dpi=args.dpi)
    grid = fig.add_gridspec(2, 4, width_ratios=[1.2, 1, 1, 1],
                            wspace=0.02, hspace=0.06)
    ax_bev = fig.add_subplot(grid[:, 0])
    _draw_bev(ax_bev, nusc, sample, draw_anns, original_tokens, class_cache,
              args.bev_range, args.labels)
    for i, cam in enumerate(CAMERAS):
        row, col = divmod(i, 3)
        ax = fig.add_subplot(grid[row, col + 1])
        _draw_camera(ax, nusc, sample, cam, draw_anns, original_tokens,
                     class_cache, args.camera_range, args.labels)
    fig.suptitle(title, fontsize=14)
    fig.subplots_adjust(top=0.92, bottom=0.08, left=0.01, right=0.99)
    _add_legend(fig)
    overview_path = out_dir / f"{stem}_overview.png"
    fig.savefig(overview_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"[viz] {scene['name']} frame {frame_idx:04d} {sample_token[:10]} "
          f"original={n_gt} zero_point={n_zero} completed={n_new} "
          f"-> {overview_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/completion.yaml")
    p.add_argument("--data-root", default=None)
    p.add_argument("--annotations",
                   default="outputs/v1.0-trainval-permanence/completed/sample_annotation.json")
    p.add_argument("--boxes", default="outputs/work/completed_boxes.json")
    p.add_argument("--out-dir", default="outputs/visualizations")
    p.add_argument("--scene", default=None,
                   help="scene name like scene-0003, or scene token")
    p.add_argument("--sample", default=None, help="32-char sample token")
    p.add_argument("--list", action="store_true",
                   help="list scene / sample tokens with completed boxes")
    p.add_argument("--list-limit", type=int, default=20)
    p.add_argument("--all", action="store_true",
                   help="render all samples with completed boxes")
    p.add_argument("--max-samples", type=int, default=5)
    p.add_argument("--stride", type=int, default=1,
                   help="render every Nth candidate sample")
    p.add_argument("--gap-type", choices=["temporary", "terminal"], default=None)
    p.add_argument("--overview-only", action="store_true",
                   help="only write the combined overview image")
    p.add_argument("--labels", action="store_true",
                   help="draw class labels on completed boxes")
    p.add_argument("--hide-original", action="store_true",
                   help="only draw completed boxes")
    p.add_argument("--dpi", type=int, default=130)
    p.add_argument("--bev-range", type=float, default=50.0)
    p.add_argument("--camera-range", type=float, default=60.0)
    args = p.parse_args()

    cfg = load_config(_resolve(args.config))
    nusc = load_nusc(cfg, args.data_root)
    boxes = load_json(_resolve(args.boxes)).get("boxes", [])
    if args.gap_type:
        boxes = [b for b in boxes if b.get("gap_type") == args.gap_type]
    boxed_by_sample = _boxes_by_sample(boxes)

    if args.list:
        _print_candidates(nusc, boxed_by_sample, args)
        return

    annotations = load_json(_resolve(args.annotations))
    original_tokens = {a["token"] for a in nusc.sample_annotation}
    zero_total = sum(_is_zero_point(a) for a in nusc.sample_annotation)
    print(f"[viz] original zero-point annotations: {zero_total}", flush=True)
    merged_by_sample = _annotations_by_sample(annotations)
    samples = _candidate_samples(nusc, boxed_by_sample, merged_by_sample, args)

    out_root = _resolve(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[viz] {len(samples)} samples, out={out_root}", flush=True)
    class_cache: dict[str, str] = {}
    scene_indices: dict[str, dict[str, int]] = {}
    for sample_token in samples:
        anns = merged_by_sample.get(sample_token, [])
        if not anns:
            print(f"[viz] skip {sample_token}: no annotations", flush=True)
            continue
        scene_token = nusc.get("sample", sample_token)["scene_token"]
        if scene_token not in scene_indices:
            scene_indices[scene_token] = _scene_frame_indices(
                nusc, nusc.get("scene", scene_token))
        frame_idx = scene_indices[scene_token][sample_token]
        _render_sample(nusc, sample_token, anns, original_tokens,
                       class_cache, out_root, args, frame_idx)


if __name__ == "__main__":
    main()
