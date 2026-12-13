#!/usr/bin/env python3
"""Validate completed nuScenes annotation JSON files."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from completion.nusc_utils import load_json, save_json

REQUIRED = [
    "token", "sample_token", "instance_token", "visibility_token",
    "attribute_tokens", "translation", "size", "rotation",
    "prev", "next", "num_lidar_pts", "num_radar_pts",
    "provenance", "confidence", "is_occluded",
]
PROVENANCE = {"interpolated", "learned", "extrapolated"}


def _is_number_list(v, n):
    return isinstance(v, list) and len(v) == n and all(isinstance(x, (int, float)) for x in v)


def validate(data_root: str, version: str, completed_path: str, preserved_path: str,
             instance_path: str, samples_path: str, boxes_path: str, out_path: str) -> dict:
    root = Path(data_root) / version
    orig = load_json(root / "sample_annotation.json")
    comp = load_json(completed_path)
    pres = load_json(preserved_path)
    inst_orig = load_json(root / "instance.json")
    inst_comp = load_json(instance_path)
    samples = load_json(samples_path)
    boxes = load_json(boxes_path).get("boxes", [])

    errors: list[str] = []
    orig_by = {a["token"]: a for a in orig}
    comp_by = {a["token"]: a for a in comp}
    pres_by = {a["token"]: a for a in pres}

    if len(comp_by) != len(comp):
        errors.append("duplicate tokens in completed_links")
    if len(pres_by) != len(pres):
        errors.append("duplicate tokens in preserved_links")

    # Original annotations must be unchanged except prev/next in completed links.
    for token, a in orig_by.items():
        b = comp_by.get(token)
        if b is None:
            errors.append(f"original token missing in completed_links: {token}")
            continue
        for k, v in a.items():
            if k in ("prev", "next"):
                continue
            if b.get(k) != v:
                errors.append(f"original field changed: {token}.{k}")
        p = pres_by.get(token)
        if p != a:
            errors.append(f"original record changed in preserved_links: {token}")

    # New records.
    new = [a for a in comp if a["token"] not in orig_by]
    for a in new:
        for k in REQUIRED:
            if k not in a:
                errors.append(f"new record missing {k}: {a.get('token')}")
        if len(a.get("token", "")) != 32:
            errors.append(f"bad token length: {a.get('token')}")
        if not _is_number_list(a.get("translation"), 3):
            errors.append(f"bad translation: {a.get('token')}")
        if not _is_number_list(a.get("size"), 3):
            errors.append(f"bad size: {a.get('token')}")
        if not _is_number_list(a.get("rotation"), 4):
            errors.append(f"bad rotation: {a.get('token')}")
        if a.get("visibility_token") != "1":
            errors.append(f"bad visibility: {a.get('token')}")
        if a.get("num_lidar_pts") != 0 or a.get("num_radar_pts") != 0:
            errors.append(f"bad point counts: {a.get('token')}")
        if a.get("is_occluded") != 1:
            errors.append(f"bad is_occluded: {a.get('token')}")
        if a.get("provenance") not in PROVENANCE:
            errors.append(f"bad provenance: {a.get('token')}")
        c = a.get("confidence")
        if not isinstance(c, (int, float)) or c < 0 or c > 1:
            errors.append(f"bad confidence: {a.get('token')}")
        if not isinstance(a.get("attribute_tokens"), list):
            errors.append(f"bad attribute_tokens: {a.get('token')}")

    # Every new annotation must live on a real sample; the devkit rebuilds
    # sample['anns'] from sample_annotation.json, so sample.json is not checked here.
    sample_by = {s["token"]: s for s in samples}
    for a in new:
        if a["sample_token"] not in sample_by:
            errors.append(f"unknown sample_token: {a.get('token')}")

    # Instance counts / last token.
    comp_by_inst = Counter(a["instance_token"] for a in comp)
    for inst in inst_comp:
        if inst.get("nbr_annotations") != comp_by_inst.get(inst["token"], 0):
            errors.append(f"instance count mismatch: {inst['token']}")
    orig_inst = {i["token"]: i for i in inst_orig}
    for inst in inst_comp:
        o = orig_inst.get(inst["token"])
        if o and inst.get("first_annotation_token") != o.get("first_annotation_token"):
            errors.append(f"first_annotation_token changed: {inst['token']}")

    # Box count consistency (duplicate sample/instance boxes are skipped by merge).
    unique_boxes = {(b["instance_token"], b["sample_token"]) for b in boxes}
    if len(unique_boxes) != len(new):
        errors.append(f"box/annotation count mismatch: boxes={len(unique_boxes)} new={len(new)}")

    stats = Counter()
    for b in boxes:
        stats[f"class:{b.get('class_name', '')}"] += 1
        stats[f"gap_type:{b.get('gap_type', '')}"] += 1
        stats[f"provenance:{b.get('provenance', '')}"] += 1
        stats[f"expert:{b.get('expert', '')}"] += 1

    report = {
        "ok": not errors,
        "errors": errors[:200],
        "counts": {
            "original": len(orig),
            "original_zero_point": sum(
                1 for a in orig
                if int(a.get("num_lidar_pts", 0)) + int(a.get("num_radar_pts", 0)) == 0
            ),
            "completed": len(comp),
            "new": len(new),
            "instances": len(inst_comp),
            "stats": dict(sorted(stats.items())),
        },
    }
    save_json(out_path, report)
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="/data2/nuscenes")
    p.add_argument("--version", default="v1.0-trainval")
    p.add_argument("--completed", default="outputs/v1.0-trainval-permanence/completed/sample_annotation.json")
    p.add_argument("--preserved", default="outputs/v1.0-trainval-permanence/preserved/sample_annotation.json")
    p.add_argument("--instances", default="outputs/v1.0-trainval-permanence/completed/instance.json")
    p.add_argument("--samples", default="outputs/v1.0-trainval-permanence/completed/sample.json")
    p.add_argument("--boxes", default="outputs/work/completed_boxes.json")
    p.add_argument("--out", default="outputs/v1.0-trainval-permanence/reports/validation_report.json")
    args = p.parse_args()
    report = validate(args.data_root, args.version, args.completed, args.preserved,
                      args.instances, args.samples, args.boxes, args.out)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
