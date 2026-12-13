#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from common.eval_gaps import evaluate  # noqa: E402


def _fmt(agg, key):
    value = agg.get(key, {}).get("mean")
    return f"{value:.4f}" if value is not None else "-"


def print_summary(res):
    metrics = [
        ("l2_mean", "L2"),
        ("l2_final", "L2_final"),
        ("yaw_mae", "yaw"),
        ("bev_iou", "IoU"),
        ("map_dist_mean", "map_dist"),
        ("left_boundary_l2", "L2_left"),
        ("right_boundary_l2", "L2_right"),
    ]
    header = f"{'class':<20}{'gaps':>7}" + "".join(f"{name:>11}" for _, name in metrics)
    print(header)
    rows = [("ALL", res["overall"])] + list(res["by_class"].items())
    for name, agg in rows:
        values = "".join(f"{_fmt(agg, key):>11}" for key, _ in metrics)
        print(f"{name:<20}{agg.get('num_gaps', 0):>7}{values}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True)
    p.add_argument("--gt", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-csv", required=True)
    args = p.parse_args()
    res = evaluate(args.pred, args.gt, args.out_json, args.out_csv)
    print_summary(res)
    macro = res.get("macro", {})
    if macro.get("l2_mean") is not None:
        print(f"macro L2 over {macro['num_classes']} classes: {macro['l2_mean']:.4f}")
    print(json.dumps(res["overall"], indent=2))


if __name__ == "__main__":
    main()
