#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from common.maps import vectorize_gaps  # noqa: E402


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
