"""Shared helpers for the completion pipeline.

Only nuScenes-specific imports are lazy so the merge/CTRA/validation modules
can be tested without installing nuscenes-devkit.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QCS_SRC = PROJECT_ROOT / "experts" / "qcs_style" / "src"
if str(QCS_SRC) not in sys.path:
    sys.path.insert(0, str(QCS_SRC))

VEHICLE_CLASSES = {
    "car", "truck", "bus", "trailer", "construction_vehicle",
}


def load_config(path: str | Path) -> dict:
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))


def load_nusc(config: dict, data_root: str | None = None):
    from nuscenes.nuscenes import NuScenes
    root = data_root or config.get("data_root") or "/data2/nuscenes"
    version = config.get("project", {}).get("version", "v1.0-trainval")
    return NuScenes(version=version, dataroot=root, verbose=False)


def init_cuda(device: str, tag: str = "cuda") -> None:
    """Force torch's lazy CUDA init before anything else loads a C++ runtime.

    Loading shapely (GEOS) first makes the Python-side CUDA init crash in this
    environment, so it has to happen before the nuScenes devkit and shapely are
    imported. torch.zeros goes through that init while model.to() does not.
    """
    if not str(device).startswith("cuda"):
        return
    import torch
    print(f"[{tag}] initializing CUDA {device} ...", flush=True)
    torch.zeros(1, device=device)
    print(f"[{tag}] CUDA ready on {device}", flush=True)


def split_scene_tokens(nusc, config: dict) -> dict[str, list[str]]:
    from common.nuscenes_gaps import get_split_scenes, resolve_scene_tokens
    version = config.get("project", {}).get("version", "v1.0-trainval")
    out = {}
    for split in config.get("project", {}).get("splits", ["train", "val"]):
        names = get_split_scenes(version, split)
        out[split] = resolve_scene_tokens(nusc, names)
    return out


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_to_quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]


def quat_to_yaw(q: Sequence[float]) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _local_velocity(state: dict, origin: Sequence[float]) -> tuple[float, float]:
    vx, vy = state.get("velocity", [0.0, 0.0])
    oyaw = float(origin[2])
    c, s = math.cos(oyaw), math.sin(oyaw)
    return c * vx + s * vy, -s * vx + c * vy


def local_to_global(x: float, y: float, origin: Sequence[float]) -> tuple[float, float]:
    ox, oy, oyaw = float(origin[0]), float(origin[1]), float(origin[2])
    c, s = math.cos(oyaw), math.sin(oyaw)
    return c * x - s * y + ox, s * x + c * y + oy


def state_xy(state: dict) -> tuple[float, float]:
    if "local_translation" in state:
        return float(state["local_translation"][0]), float(state["local_translation"][1])
    return float(state["translation"][0]), float(state["translation"][1])


def state_yaw(state: dict) -> float:
    return float(state.get("local_yaw", state.get("yaw", 0.0)))


def state_size(state: dict) -> list[float]:
    size = state.get("size", [1.0, 1.0, 1.0])
    return [float(size[0]), float(size[1]), float(size[2])]


def make_rotation(yaw: float) -> list[float]:
    return yaw_to_quat(yaw)


def interpolate_z(left: dict, right: dict | None, timestamp: int) -> float:
    lz = float(left["translation"][2])
    if right is None:
        return lz
    rz = float(right["translation"][2])
    t0, t1 = int(left["timestamp"]), int(right["timestamp"])
    if t1 <= t0:
        return lz
    u = min(max((timestamp - t0) / (t1 - t0), 0.0), 1.0)
    return lz + (rz - lz) * u


def class_is_vehicle(class_name: str) -> bool:
    return class_name in VEHICLE_CLASSES
