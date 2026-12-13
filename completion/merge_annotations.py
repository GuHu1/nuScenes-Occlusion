#!/usr/bin/env python3
"""Merge completed boxes into sample_annotation.json and instance.json."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import uuid
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from completion.nusc_utils import load_config, load_json, save_json


def _new_annotation(box: dict) -> dict:
    return {
        "token": uuid.uuid4().hex,
        "sample_token": box["sample_token"],
        "instance_token": box["instance_token"],
        "visibility_token": "1",
        "attribute_tokens": [],
        "translation": [float(v) for v in box["translation"]],
        "size": [float(v) for v in box["size"]],
        "rotation": [float(v) for v in box["rotation"]],
        "prev": "",
        "next": "",
        "num_lidar_pts": 0,
        "num_radar_pts": 0,
        "provenance": box["provenance"],
        "confidence": float(box["confidence"]),
        "is_occluded": 1,
    }


def _link_chain(records: list[dict]) -> None:
    for i, rec in enumerate(records):
        rec["prev"] = records[i - 1]["token"] if i > 0 else ""
        rec["next"] = records[i + 1]["token"] if i + 1 < len(records) else ""


def _write_table(path: Path, rows: list[dict]) -> None:
    """Write a table in the official nuScenes layout (one field per line)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(rows, f, ensure_ascii=False, indent=0)


def _velocity_sidecar(boxes: list[dict]) -> dict[tuple[str, str], list[float]]:
    by_inst = defaultdict(list)
    for b in boxes:
        by_inst[b["instance_token"]].append(b)
    out = {}
    for inst, seq in by_inst.items():
        seq.sort(key=lambda x: x["timestamp"])
        for i, b in enumerate(seq):
            if len(seq) == 1:
                out[(inst, b["sample_token"])] = [0.0, 0.0]
                continue
            a = seq[max(0, i - 1)]
            c = seq[min(len(seq) - 1, i + 1)]
            dt = max((c["timestamp"] - a["timestamp"]) / 1e6, 1e-3)
            out[(inst, b["sample_token"])] = [
                (c["translation"][0] - a["translation"][0]) / dt,
                (c["translation"][1] - a["translation"][1]) / dt,
            ]
    return out


def merge(data_root: str, version: str, boxes_path: str, out_dir: str) -> dict:
    root = Path(data_root) / version
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    anns = load_json(root / "sample_annotation.json")
    instances = load_json(root / "instance.json")
    samples = load_json(root / "sample.json")
    boxes = load_json(boxes_path).get("boxes", [])
    ts = {s["token"]: int(s["timestamp"]) for s in samples}
    by_inst_orig = defaultdict(list)
    inst_order = []
    for a in anns:
        inst = a["instance_token"]
        if inst not in by_inst_orig:
            inst_order.append(inst)
        by_inst_orig[inst].append(a)

    by_inst_new = defaultdict(list)
    for b in boxes:
        by_inst_new[b["instance_token"]].append(b)

    merged_anns: list[dict] = []
    completed_anns: list[dict] = []
    preserved_anns: list[dict] = []
    new_tokens: set[str] = set()

    for inst in inst_order:
        orig = sorted(by_inst_orig[inst], key=lambda a: ts.get(a["sample_token"], 0))
        new = []
        seen = set()
        for b in sorted(by_inst_new.get(inst, []), key=lambda x: x["timestamp"]):
            if b["sample_token"] in seen:
                continue
            seen.add(b["sample_token"])
            rec = _new_annotation(b)
            new.append(rec)
            new_tokens.add(rec["token"])
        merged = sorted(orig + new, key=lambda a: ts.get(a["sample_token"], 0))
        merged_anns.extend(merged)

        # Completed links: rebuild every chain including new boxes.
        comp = [dict(a) for a in merged]
        _link_chain(comp)
        completed_anns.extend(comp)

        # Preserved links: original links unchanged; new boxes point to their
        # adjacent records but the original chain does not pass through them.
        pres = [dict(a) for a in orig]
        if new:
            new_sorted = sorted(new, key=lambda a: ts.get(a["sample_token"], 0))
            pres.extend(new_sorted)
        pres = sorted(pres, key=lambda a: ts.get(a["sample_token"], 0))
        new_token_set = {a["token"] for a in new}
        for i, rec in enumerate(pres):
            if rec["token"] in new_token_set:
                rec["prev"] = pres[i - 1]["token"] if i > 0 else ""
                rec["next"] = pres[i + 1]["token"] if i + 1 < len(pres) else ""
        preserved_anns.extend(pres)

    # Update instances from merged chains.
    merged_by_inst = defaultdict(list)
    for a in merged_anns:
        merged_by_inst[a["instance_token"]].append(a)
    inst_out = []
    inst_pres = []
    for inst in instances:
        rec = dict(inst)
        seq = sorted(merged_by_inst.get(inst["token"], []),
                     key=lambda a: ts.get(a["sample_token"], 0))
        if seq:
            rec["nbr_annotations"] = len(seq)
            rec["last_annotation_token"] = seq[-1]["token"]
        inst_out.append(rec)
        # The preserved chain does not pass through completion boxes, so its tail
        # stays the original last annotation while the count matches the table.
        pres_rec = dict(inst)
        if seq:
            pres_rec["nbr_annotations"] = len(seq)
        inst_pres.append(pres_rec)

    completed_dir = out / "completed"
    preserved_dir = out / "preserved"
    sidecar_dir = out / "sidecar"
    reports_dir = out / "reports"
    for path in (completed_dir, preserved_dir, sidecar_dir, reports_dir):
        path.mkdir(parents=True, exist_ok=True)
    completed_path = completed_dir / "sample_annotation.json"
    preserved_path = preserved_dir / "sample_annotation.json"
    instance_paths = [completed_dir / "instance.json", preserved_dir / "instance.json"]
    sample_paths = [completed_dir / "sample.json", preserved_dir / "sample.json"]
    report_path = reports_dir / "merge_report.json"

    _write_table(completed_path, completed_anns)
    _write_table(preserved_path, preserved_anns)
    _write_table(instance_paths[0], inst_out)
    _write_table(instance_paths[1], inst_pres)

    # sample.json keeps the original table layout. The nuScenes devkit rebuilds
    # sample['anns'] from sample_annotation.json, so nothing has to be appended here.
    for path in sample_paths:
        _write_table(path, samples)

    # Sidecar.
    vel = _velocity_sidecar(boxes)
    sidecar = []
    for b in boxes:
        gap_parts = b.get("gap_id", "").split(":")
        sidecar.append({
            "scene_token": b.get("scene_token", ""),
            "sample_token": b["sample_token"],
            "instance_token": b["instance_token"],
            "class_name": b.get("class_name", ""),
            "translation": b["translation"],
            "size": b["size"],
            "rotation": b["rotation"],
            "velocity_global": vel.get((b["instance_token"], b["sample_token"]), [0.0, 0.0]),
            "provenance": b.get("provenance", ""),
            "expert": b.get("expert", ""),
            "confidence": float(b.get("confidence", 0.0)),
            "is_occluded": 1,
            "attribute_tokens_inferred": [],
            "gap_type": b.get("gap_type", ""),
            "gap_start": gap_parts[2] if len(gap_parts) > 2 else "",
            "gap_end": gap_parts[3] if len(gap_parts) > 3 else "",
        })
    with open(sidecar_dir / "completed_boxes_sidecar.jsonl", "w",
              encoding="utf-8", newline="\n") as f:
        for row in sidecar:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if sidecar:
        with open(sidecar_dir / "completed_boxes_sidecar.csv", "w",
                  encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sidecar[0].keys()),
                               lineterminator="\n")
            w.writeheader()
            for row in sidecar:
                w.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                            for k, v in row.items()})

    stats = Counter()
    for b in boxes:
        stats[f"class:{b.get('class_name', '')}"] += 1
        stats[f"gap_type:{b.get('gap_type', '')}"] += 1
        stats[f"provenance:{b.get('provenance', '')}"] += 1
        stats[f"expert:{b.get('expert', '')}"] += 1
    report = {
        "original_annotations": len(anns),
        "original_zero_point": sum(
            1 for a in anns
            if int(a.get("num_lidar_pts", 0)) + int(a.get("num_radar_pts", 0)) == 0
        ),
        "completed_annotations": len(merged_anns),
        "new_boxes": len(new_tokens),
        "instances": len(inst_out),
        "counts": dict(sorted(stats.items())),
    }
    save_json(report_path, report)
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/completion.yaml")
    p.add_argument("--data-root", default="/data2/nuscenes")
    p.add_argument("--version", default="v1.0-trainval")
    p.add_argument("--boxes", default="outputs/work/completed_boxes.json")
    p.add_argument("--out-dir", default="outputs/v1.0-trainval-permanence")
    args = p.parse_args()
    cfg = load_config(args.config)
    version = args.version or cfg.get("project", {}).get("version", "v1.0-trainval")
    report = merge(args.data_root, version, args.boxes, args.out_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
