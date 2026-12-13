"""Lightweight nuScenes vectorized-map extraction for gap completion."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.map_expansion.map_api import NuScenesMap
from tqdm import tqdm


def _local_polyline(points: Sequence[Sequence[float]], origin: Sequence[float],
                    points_per_lane: int) -> Tuple[np.ndarray, np.ndarray]:
    ox, oy, oyaw = float(origin[0]), float(origin[1]), float(origin[2])
    c, s = math.cos(oyaw), math.sin(oyaw)
    out = np.zeros((points_per_lane, 4), dtype=np.float32)
    mask = np.zeros((points_per_lane,), dtype=np.float32)
    if len(points) < 2:
        return out, mask
    # Resample uniformly by index; nuScenes arcline paths are already dense.
    idxs = np.linspace(0, len(points) - 1, min(points_per_lane, len(points))).astype(int)
    pts = np.asarray([points[i] for i in idxs], dtype=np.float32)
    xs = c * (pts[:, 0] - ox) + s * (pts[:, 1] - oy)
    ys = -s * (pts[:, 0] - ox) + c * (pts[:, 1] - oy)
    # Direction from finite differences.
    dx = np.zeros_like(xs)
    dy = np.zeros_like(ys)
    if len(xs) > 1:
        dx[:-1] = xs[1:] - xs[:-1]
        dy[:-1] = ys[1:] - ys[:-1]
        dx[-1], dy[-1] = dx[-2], dy[-2]
    n = len(xs)
    out[:n, 0] = xs
    out[:n, 1] = ys
    out[:n, 2] = dx
    out[:n, 3] = dy
    mask[:n] = 1.0
    return out, mask


def _seg_pose(seg, key):
    if isinstance(seg, dict):
        return seg.get(key)
    return getattr(seg, key, None)


def _lane_points(nusc_map: NuScenesMap, token: str, record: dict) -> List[Tuple[float, float]]:
    try:
        path = nusc_map.get_arcline_path(token)
        pts = []
        for seg in path:
            start = _seg_pose(seg, "start_pose")
            end = _seg_pose(seg, "end_pose")
            if start is not None and end is not None:
                x0, y0 = float(start[0]), float(start[1])
                x1, y1 = float(end[0]), float(end[1])
                n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 1.0) + 1)
                for k in range(n):
                    t = k / (n - 1)
                    pts.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
            elif start is not None:
                pts.append((float(start[0]), float(start[1])))
            elif end is not None:
                pts.append((float(end[0]), float(end[1])))
            elif len(seg) >= 2:
                pts.append((float(seg[0]), float(seg[1])))
        dedup = []
        for p in pts:
            if not dedup or abs(p[0] - dedup[-1][0]) > 1e-6 or abs(p[1] - dedup[-1][1]) > 1e-6:
                dedup.append(p)
        if len(dedup) >= 2:
            return dedup
    except Exception:
        pass
    except Exception:
        return []


def vectorize_gaps(gaps_path: str | Path, data_root: str, version: str, out_path: str | Path,
                   radius: float = 60.0, max_lanes: int = 24, points_per_lane: int = 20) -> dict:
    data = json.loads(Path(gaps_path).read_text(encoding="utf-8"))
    gaps = data["gaps"]
    print(f"[maps] loading NuScenes metadata: {len(gaps)} gaps", flush=True)
    nusc = NuScenes(version=version, dataroot=data_root, verbose=False)
    map_cache: Dict[str, NuScenesMap] = {}
    record_cache: Dict[str, Dict[str, dict]] = {}
    lane_cache: Dict[tuple, List[Tuple[float, float]]] = {}
    scene_loc: Dict[str, str] = {}
    stats = {"tokens": 0, "records": 0, "points": 0}
    for scene in nusc.scene:
        log = nusc.get("log", scene["log_token"])
        scene_loc[scene["token"]] = log["location"]

    for gap in tqdm(gaps, desc="vectorize maps", ncols=100):
        scene_token = gap["scene_token"]
        map_name = scene_loc[scene_token]
        if map_name not in map_cache:
            print(f"[maps] loading map: {map_name}", flush=True)
            map_cache[map_name] = NuScenesMap(dataroot=data_root, map_name=map_name)
            index = {}
            for table in ("lane", "lane_connector"):
                for record in getattr(map_cache[map_name], table):
                    index[record["token"]] = record
            record_cache[map_name] = index
        nusc_map = map_cache[map_name]
        origin = gap["meta"]["origin"]
        ox, oy = float(origin[0]), float(origin[1])
        records = nusc_map.get_records_in_radius(ox, oy, radius, ["lane", "lane_connector"])
        tokens = []
        for key in ("lane", "lane_connector"):
            tokens.extend(records.get(key, []))
        # Deduplicate, compute centerline points, then keep the nearest lanes.
        seen = set()
        candidates = []
        for token in tokens:
            if token in seen:
                continue
            seen.add(token)
            stats["tokens"] += 1
            record = record_cache[map_name].get(token)
            if not record:
                continue
            stats["records"] += 1
            cache_key = (map_name, token)
            pts = lane_cache.get(cache_key)
            if pts is None:
                pts = _lane_points(nusc_map, token, record)
                lane_cache[cache_key] = pts
            if len(pts) < 2:
                continue
            stats["points"] += 1
            d = min(math.hypot(x - ox, y - oy) for x, y in pts)
            candidates.append((d, token, pts))
        candidates.sort(key=lambda item: item[0])
        polylines = []
        for _, token, pts in candidates[:max_lanes]:
            arr, mask = _local_polyline(pts, origin, points_per_lane)
            arr = np.round(arr, 3)
            polylines.append({"points": arr.tolist(), "mask": mask.tolist()})
        gap["map_polylines"] = polylines

    with_map = sum(1 for g in gaps if g.get("map_polylines"))
    print(f"[maps] tokens={stats['tokens']} records={stats['records']} "
          f"points={stats['points']} gaps_with_map={with_map}/{len(gaps)}", flush=True)
    if with_map == 0:
        raise SystemExit("No map polylines generated; check DATA/maps and scene locations")

    data["meta"]["map"] = {
        "radius": radius,
        "max_lanes": max_lanes,
        "points_per_lane": points_per_lane,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=0, ensure_ascii=False)
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gaps", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--version", default="v1.0-trainval")
    p.add_argument("--out", required=True)
    p.add_argument("--radius", type=float, default=60.0)
    p.add_argument("--max-lanes", type=int, default=24)
    p.add_argument("--points-per-lane", type=int, default=20)
    args = p.parse_args()
    vectorize_gaps(args.gaps, args.data_root, args.version, args.out,
                   args.radius, args.max_lanes, args.points_per_lane)


if __name__ == "__main__":
    main()
