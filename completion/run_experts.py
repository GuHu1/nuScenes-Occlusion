#!/usr/bin/env python3
"""Run QCStyle, CTRA and LAFormer experts, then fuse their outputs by route."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from completion.nusc_utils import (
    PROJECT_ROOT,
    QCS_SRC,
    init_cuda,
    interpolate_z,
    load_config,
    load_json,
    make_rotation,
    save_json,
)
from experts.ctra import CTRAExpert
from experts.laformer import LAFormerExpert

PROJECT = PROJECT_ROOT


def _resolve(path_value: str) -> Path:
    p = Path(path_value)
    return p if p.is_absolute() else PROJECT / p


def _enrich_qcs_frame(frame: dict, target: dict) -> dict:
    missing = {m["sample_token"]: m for m in target.get("missing", [])}
    m = missing.get(frame["sample_token"])
    yaw = float(frame.get("yaw", 0.0))
    z = float(frame.get("translation", [0.0, 0.0, 0.0])[2])
    if m is not None and target.get("history") and target.get("future"):
        z = interpolate_z(target["history"][-1], target["future"][0],
                          int(m["timestamp"]))
    size = target.get("anchors", {}).get("size")
    if size is None and target.get("history"):
        size = target["history"][-1].get("size", [1.0, 1.0, 1.0])
    return {
        "gap_id": target["gap_id"],
        "scene_token": target["scene_token"],
        "instance_token": target["instance_token"],
        "class_name": target["class_name"],
        "gap_type": target["gap_type"],
        "sample_token": frame["sample_token"],
        "timestamp": int(frame.get("timestamp", m["timestamp"] if m else 0)),
        "translation": [float(frame["translation"][0]), float(frame["translation"][1]), float(z)],
        "size": [float(v) for v in (size or [1.0, 1.0, 1.0])],
        "rotation": frame.get("rotation") or make_rotation(yaw),
        "yaw": yaw,
        "confidence": float(frame.get("confidence", 0.0)),
        "provenance": "learned",
        "expert": "qcs_style",
    }


def _fuse_target(target: dict, qcs_frames: list[dict], cfg: dict,
                 ctra: CTRAExpert, laformer: LAFormerExpert) -> list[dict]:
    qcs_conf = float(cfg.get("routing", {}).get("qcs_confidence", 0.3))
    if target.get("gap_type") == "terminal":
        return laformer.predict(target, cfg)
    ctra_frames = ctra.predict(target, cfg)
    if target.get("route") != "qcs":
        return ctra_frames
    qcs_by_sample = {f["sample_token"]: f for f in qcs_frames}
    ctra_by_sample = {f["sample_token"]: f for f in ctra_frames}
    fused = []
    for m in target.get("missing", []):
        token = m["sample_token"]
        qf = qcs_by_sample.get(token)
        if qf is not None and float(qf.get("confidence", 0.0)) >= qcs_conf:
            fused.append(_enrich_qcs_frame(qf, target))
        else:
            cf = ctra_by_sample.get(token)
            if cf is not None:
                fused.append(cf)
    return fused


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/completion.yaml")
    p.add_argument("--targets", default=None)
    p.add_argument("--qcs-ckpt", default=None)
    p.add_argument("--laformer-ckpt", default=None)
    p.add_argument("--qcs-pred", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--reuse-qcs", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config)
    paths = cfg.get("paths", {})
    targets_path = _resolve(args.targets or paths.get("targets_map", "outputs/work/completion_targets_map.json"))
    qcs_pred_path = _resolve(args.qcs_pred or paths.get("qcs_pred", "outputs/work/qcs_targets_pred.json"))
    out_path = _resolve(args.out or paths.get("completed_boxes", "outputs/work/completed_boxes.json"))
    qcs_ckpt = _resolve(args.qcs_ckpt or paths.get("qcs_ckpt", "experts/qcs_style/outputs/checkpoints/qcs_multiclass_final/best.pt"))
    laformer_ckpt = _resolve(args.laformer_ckpt or paths.get(
        "laformer_ckpt", "experts/laformer/outputs/best.pt"))
    allow_fallback = bool(cfg.get("laformer_allow_ctra_fallback", True))

    init_cuda(args.device, tag="experts")

    data = load_json(targets_path)
    targets = data.get("gaps", [])
    if not targets:
        raise SystemExit(f"No targets in {targets_path}")

    qcs_targets = [t for t in targets if t.get("route") == "qcs"]
    qcs_targets_path = _resolve(paths.get("qcs_targets", "outputs/work/qcs_targets.json"))
    if qcs_targets and not (args.reuse_qcs and qcs_pred_path.exists()):
        save_json(qcs_targets_path, {"meta": data.get("meta", {}), "gaps": qcs_targets})
        if not qcs_ckpt.exists():
            raise SystemExit(f"QCStyle checkpoint not found: {qcs_ckpt}")
        cmd = [
            sys.executable, str(QCS_SRC / "infer.py"),
            "--ckpt", str(qcs_ckpt),
            "--gaps", str(qcs_targets_path),
            "--out", str(qcs_pred_path),
            "--batch-size", str(args.batch_size),
            "--num-workers", "0",
            "--device", args.device,
        ]
        print("[experts] " + " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    qcs_by_gap: dict[str, list[dict]] = {}
    if qcs_pred_path.exists():
        pred = load_json(qcs_pred_path)
        qcs_by_gap = {p["gap_id"]: p.get("frames", []) for p in pred.get("predictions", [])}

    boxes: list[dict] = []
    stats = Counter()
    ctra = CTRAExpert()
    laformer = LAFormerExpert(laformer_ckpt, device=args.device,
                              allow_fallback=allow_fallback)
    if not laformer_ckpt.exists():
        print(f"[experts] LAFormer checkpoint missing: {laformer_ckpt}; "
              f"ctra fallback={'on' if allow_fallback else 'off'}", flush=True)
    for target in targets:
        frames = _fuse_target(target, qcs_by_gap.get(target["gap_id"], []), cfg,
                              ctra, laformer)
        boxes.extend(frames)
        stats[f"route:{target.get('route', 'ctra')}"] += 1
        stats[f"gap_type:{target.get('gap_type', 'temporary')}"] += 1
        stats[f"class:{target.get('class_name', 'unknown')}"] += 1
        for f in frames:
            stats[f"provenance:{f.get('provenance', 'unknown')}"] += 1
            stats[f"expert:{f.get('expert', 'unknown')}"] += 1

    boxes.sort(key=lambda b: (b["instance_token"], b["timestamp"]))
    save_json(out_path, {
        "meta": {
            "targets": len(targets),
            "boxes": len(boxes),
            "qcs_targets": len(qcs_targets),
            "laformer_ckpt": str(laformer_ckpt),
            "laformer_found": laformer_ckpt.exists(),
            "counts": dict(sorted(stats.items())),
        },
        "boxes": boxes,
    })
    print(f"[experts] wrote {out_path}: {len(boxes)} boxes from {len(targets)} targets", flush=True)


if __name__ == "__main__":
    main()
