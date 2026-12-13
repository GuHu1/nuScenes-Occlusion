#!/usr/bin/env python3
"""Build pseudo-occlusion (and optionally real) gaps for QCStyle."""

import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from common.nuscenes_gaps import (  # noqa: E402
    get_split_scenes, make_pseudo_gaps, make_real_gaps,
    resolve_scene_tokens, save_json, summarize_gaps,
)
from nuscenes.nuscenes import NuScenes  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--version", default="v1.0-trainval")
    p.add_argument("--split", default="train", choices=["train", "val", "all"])
    p.add_argument("--classes", nargs="+", default=["car"])
    p.add_argument("--history-frames", type=int, default=None)
    p.add_argument("--future-frames", type=int, default=None)
    p.add_argument("--history", type=float, default=None, help="history seconds, 2Hz: 2.5 -> 5 frames")
    p.add_argument("--future", type=float, default=None, help="future seconds, 2Hz: 2.5 -> 5 frames")
    p.add_argument("--min-gap-frames", type=int, default=4)
    p.add_argument("--max-gap-frames", type=int, default=12)
    p.add_argument("--max-gaps-per-instance", type=int, default=4)
    p.add_argument("--min-gap-distance", type=float, default=3.0)
    p.add_argument("--min-gap-time", type=float, default=1.8)
    p.add_argument("--max-ego-distance", type=float, default=50.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--real", action="store_true", help="also include real gaps")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    # nuScenes keyframes are 2 Hz (0.5 s).  Accept both seconds and frames.
    args.history_frames = args.history_frames or (
        max(1, int(round(args.history / 0.5))) if args.history is not None else 5
    )
    args.future_frames = args.future_frames or (
        max(1, int(round(args.future / 0.5))) if args.future is not None else 5
    )

    nusc = NuScenes(version=args.version, dataroot=args.data_root, verbose=True)
    scenes = resolve_scene_tokens(nusc, get_split_scenes(args.version, args.split))
    gaps = make_pseudo_gaps(
        nusc, scenes, args.classes,
        history_frames=args.history_frames,
        future_frames=args.future_frames,
        min_gap_frames=args.min_gap_frames,
        max_gap_frames=args.max_gap_frames,
        max_gaps_per_instance=args.max_gaps_per_instance,
        min_gap_distance=args.min_gap_distance,
        max_ego_distance=args.max_ego_distance,
        seed=args.seed,
    )
    if args.real:
        gaps += make_real_gaps(
            nusc, scenes, args.classes,
            history_frames=args.history_frames,
            future_frames=args.future_frames,
            min_gap_time=args.min_gap_time,
            min_gap_distance=args.min_gap_distance,
            max_ego_distance=args.max_ego_distance,
        )
    if not gaps:
        raise SystemExit("No gaps generated. Check maps / data / class.")
    save_json(args.out, {
        "meta": {
            "source": "pseudo+real" if args.real else "pseudo",
            "split": args.split,
            "version": args.version,
            "classes": args.classes,
            "history_frames": args.history_frames,
            "future_frames": args.future_frames,
        },
        "gaps": gaps,
    })
    print(f"wrote {args.out}: {summarize_gaps(gaps)}")


if __name__ == "__main__":
    main()
