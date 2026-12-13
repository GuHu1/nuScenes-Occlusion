#!/usr/bin/env python3
"""Export a full nuScenes metadata directory with completion tables."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from completion.nusc_utils import PROJECT_ROOT, load_config, load_json, save_json

DEFAULT_FULL_OUT = "outputs/dataset/v1.0-trainval-completed"
DEFAULT_FULL_PRESERVED_OUT = "outputs/dataset/v1.0-trainval-preserved"


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _copy_file(src: Path, dst: Path, hardlink: bool) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if hardlink:
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def _is_skipped(path: Path) -> bool:
    name = path.name
    return (
        name.startswith(".")
        or name == "__pycache__"
        or name.endswith(".pkl")
        or name.endswith(".pkl.gz")
        or name.endswith(".pyc")
    )


def _merge_report(annotations: Path):
    path = annotations / "reports" / "merge_report.json"
    return load_json(path) if path.is_file() else None


def _resolve_tables(annotations: Path, links: str) -> dict[str, Path]:
    sample_dir = annotations / ("completed" if links == "completed" else "preserved")
    return {
        "sample_annotation.json": sample_dir / "sample_annotation.json",
        "instance.json": sample_dir / "instance.json",
        "sample.json": sample_dir / "sample.json",
    }


def _export_full(source: Path, annotations: Path, replacements: dict[str, Path],
                 out: Path, links: str, args) -> dict:
    missing = [str(path) for path in replacements.values() if not path.is_file()]
    if missing:
        raise SystemExit("missing completion outputs:\n" + "\n".join(missing))

    print("[export] mode=full", flush=True)
    print(f"[export] source={source}", flush=True)
    print(f"[export] output={out}", flush=True)
    print(f"[export] links={links} "
          f"mode={'hardlink' if args.hardlink else 'copy'}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    copied_files: list[str] = []
    copied_dirs: list[str] = []
    skipped: list[str] = []
    replaced: dict[str, dict] = {}

    for item in sorted(source.iterdir(), key=lambda p: p.name):
        if item.name in replacements or _is_skipped(item):
            skipped.append(item.name)
            continue
        if item.is_symlink():
            skipped.append(item.name)
            print(f"[export] skip symlink {item.name}", flush=True)
            continue
        if item.is_dir() and item.name in ("samples", "sweeps", "maps"):
            skipped.append(item.name)
            print(f"[export] skip data dir {item.name}", flush=True)
            continue
        target = out / item.name
        if item.is_dir():
            print(f"[export] dir  {item.name} ...", end="", flush=True)
            shutil.copytree(
                item, target, dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("*.pkl", "*.pkl.gz", "*.pyc", "__pycache__"),
            )
            copied_dirs.append(item.name)
            print("done", flush=True)
        elif item.is_file():
            print(f"[export] file {item.name} ...", end="", flush=True)
            mode = _copy_file(item, target, args.hardlink)
            copied_files.append(item.name)
            print(mode, flush=True)
        else:
            skipped.append(item.name)

    for name, src in replacements.items():
        dst = out / name
        print(f"[export] replace {name} <- {src.name} ...", end="", flush=True)
        mode = _copy_file(src, dst, args.hardlink)
        replaced[name] = {
            "source": str(src),
            "output": str(dst),
            "mode": mode,
            "bytes": dst.stat().st_size,
        }
        print(mode, flush=True)

    report = {
        "mode": "full",
        "source": str(source),
        "output": str(out),
        "links": links,
        "copy_mode": "hardlink" if args.hardlink else "copy",
        "replaced": replaced,
        "copied_files": copied_files,
        "copied_dirs": copied_dirs,
        "skipped": skipped,
    }
    merge_data = _merge_report(annotations)
    if merge_data:
        report["merge_report"] = merge_data
    save_json(out / "export_report.json", report)
    print(f"[export] wrote {out / 'export_report.json'}", flush=True)
    print(f"[export] done: {len(copied_files)} files, {len(copied_dirs)} dirs, "
          f"3 replaced", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/completion.yaml")
    parser.add_argument("--data-root", default="/data2/nuscenes")
    parser.add_argument("--version", default=None)
    parser.add_argument("--source", default=None,
                        help="original v1.0-trainval directory; overrides data-root/version")
    parser.add_argument("--annotations", default="outputs/v1.0-trainval-permanence")
    parser.add_argument("--out", default=None)
    parser.add_argument("--links", choices=["completed", "preserved"], default="completed")
    parser.add_argument("--hardlink", action="store_true",
                        help="hardlink metadata files instead of copying")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(_resolve(args.config))
    version = args.version or cfg.get("project", {}).get("version", "v1.0-trainval")
    source = _resolve(args.source) if args.source else Path(args.data_root) / version
    source = source.resolve()
    annotations = _resolve(args.annotations).resolve()

    if not source.is_dir():
        raise SystemExit(f"source metadata directory not found: {source}")

    if args.out is None:
        out = _resolve(
            DEFAULT_FULL_OUT if args.links == "completed" else DEFAULT_FULL_PRESERVED_OUT
        ).resolve()
    else:
        out = _resolve(args.out).resolve()
    if out == source or source in out.parents:
        raise SystemExit("output directory must not be inside the source metadata directory")

    replacements = _resolve_tables(annotations, args.links)
    if args.dry_run:
        print(f"[export] dry-run: source={source} output={out} "
              f"links={args.links}", flush=True)
        return

    _export_full(source, annotations, replacements, out, args.links, args)


if __name__ == "__main__":
    main()
