#!/usr/bin/env python3
"""Train QCStyle with optional DDP / AMP.

Examples:
  python -m torch.distributed.launch --nproc_per_node=4 src/train.py --config configs/qcs_style.yaml ...
  python src/train.py --config configs/qcs_style.yaml ...   # single GPU
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from data.dataset import GapDataset  # noqa: E402
from models.qcs_style import QCStyle  # noqa: E402


def load_config(path):
    if not path:
        return {}
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def collate_fn(batch):
    meta_keys = ("gap_id", "missing", "class_name")
    meta = {k: [b[k] for b in batch] for k in meta_keys}
    rest = [{k: v for k, v in b.items() if k not in meta_keys} for b in batch]
    out = default_collate(rest)
    out.update(meta)
    return out


def masked_loss(pred, gt, mask):
    # pred / gt: [B, M, 4], mask: [B, M]
    m = mask.unsqueeze(-1)
    xy_loss = (F.smooth_l1_loss(pred[..., :2], gt[..., :2], reduction="none") * m).sum() / (m.sum() * 2 + 1e-6)
    cos_loss = (1.0 - (pred[..., 2:] * gt[..., 2:]).sum(-1, keepdim=True)) * m
    cos_loss = cos_loss.sum() / (m.sum() + 1e-6)
    return xy_loss + 0.5 * cos_loss


def smooth_loss(pred, mask):
    # Second difference on consecutive valid missing frames.
    if pred.shape[1] < 3:
        return pred.sum() * 0.0
    p = pred[..., :2]
    d2 = p[:, 2:] - 2 * p[:, 1:-1] + p[:, :-2]
    m = mask[:, 2:] * mask[:, 1:-1] * mask[:, :-2]
    return (d2.abs().sum(-1) * m).sum() / (m.sum() + 1e-6)


def accel_loss(pred, mask):
    if pred.shape[1] < 3:
        return pred.sum() * 0.0
    p = pred[..., :2]
    v = p[:, 1:] - p[:, :-1]
    a = v[:, 1:] - v[:, :-1]
    m = mask[:, 2:] * mask[:, 1:-1] * mask[:, :-2]
    return (a.abs().sum(-1) * m).sum() / (m.sum() + 1e-6)


def map_distance(xy, map_pts, map_mask):
    # xy: [B,M,2], map_pts: [B,L,P,4], map_mask: [B,L,P] -> [B,M]
    d2 = (xy[:, :, None, None, :] - map_pts[:, None, :, :, :2]).pow(2).sum(-1)
    d2 = d2.masked_fill(map_mask[:, None] < 0.5, torch.finfo(d2.dtype).max)
    return d2.min(dim=-1).values.min(dim=-1).values.add(1e-6).sqrt()


def collision_loss(pred, neighbor_at_query, target_size, mask):
    # pred: [B,M,4]; neighbor_at_query: [B,M,N,4] -> x, y, mask, half_diagonal
    d = (pred[..., :2][:, :, None, :] - neighbor_at_query[..., :2]).pow(2).sum(-1).add(1e-6).sqrt()
    valid = neighbor_at_query[..., 2] * mask[:, :, None]
    target_radius = 0.5 * torch.sqrt(target_size[:, 0].pow(2) + target_size[:, 1].pow(2))
    radius = target_radius[:, None, None] + neighbor_at_query[..., 3]
    pen = F.relu(radius - d) * valid
    return pen.sum() / (valid.sum() + 1e-6)


def confidence_loss(conf, pred, gt, mask, tau=1.0):
    l2 = (pred[..., :2] - gt[..., :2]).pow(2).sum(-1).add(1e-6).sqrt()
    target = torch.exp(-l2 / tau).detach()
    conf = torch.nan_to_num(conf.float(), nan=0.5).clamp(1e-4, 1.0 - 1e-4)
    target = torch.nan_to_num(target.float(), nan=0.5).clamp(1e-4, 1.0 - 1e-4)
    with torch.cuda.amp.autocast(enabled=False):
        loss = F.binary_cross_entropy(conf, target, reduction="none")
    return (loss * mask).sum() / (mask.sum() + 1e-6)


def boundary_velocity_loss(pred, hist, fut, query_t, mask):
    """Match the predicted velocity at both gap boundaries to anchor velocity."""
    b, m, _ = pred.shape
    idx = torch.arange(m, device=pred.device)[None].expand(b, m)
    valid = mask > 0.5
    first_idx = torch.where(valid, idx, torch.full_like(idx, m)).min(dim=1).values
    last_idx = torch.where(valid, idx, torch.full_like(idx, -1)).max(dim=1).values
    has = last_idx >= 0
    first_idx = first_idx.clamp(0, m - 1)
    last_idx = last_idx.clamp(0, m - 1)
    ar = torch.arange(b, device=pred.device)
    first = pred[ar, first_idx, :2]
    last = pred[ar, last_idx, :2]
    q0 = query_t[ar, first_idx].clamp_min(1e-3)
    q1 = query_t[ar, last_idx]
    t_right = fut[:, 0, 6]
    dt_right = (t_right - q1).clamp_min(1e-3)

    v_left_pred = (first - hist[:, -1, :2]) / q0[:, None]
    v_left_gt = hist[:, -1, 4:6]
    v_right_pred = (fut[:, 0, :2] - last) / dt_right[:, None]
    v_right_gt = fut[:, 0, 4:6]

    loss = (v_left_pred - v_left_gt).abs().sum(-1) + (v_right_pred - v_right_gt).abs().sum(-1)
    w = has.float()
    return (loss * w).sum() / (2.0 * w.sum() + 1e-6)


def move(batch, device):
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/qcs_style.yaml")
    p.add_argument("--train-gaps", required=True)
    p.add_argument("--val-gaps", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--local_rank", type=int, default=0)  # torch.distributed.launch
    args = p.parse_args()

    cfg = load_config(args.config)
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})
    epochs = args.epochs or train_cfg.get("epochs", 60)
    batch_size = args.batch_size or train_cfg.get("batch_size", 64)
    lr = args.lr or train_cfg.get("lr", 2e-4)
    num_workers = args.num_workers or train_cfg.get("num_workers", 8)

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    if ddp:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=15))
        torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    rank0 = (not ddp) or local_rank == 0

    train_ds = GapDataset(args.train_gaps)
    val_ds = GapDataset(args.val_gaps)

    train_sampler = torch.utils.data.distributed.DistributedSampler(train_ds, shuffle=True) if ddp else None
    train_dl = DataLoader(
        train_ds, batch_size=batch_size, shuffle=(train_sampler is None),
        sampler=train_sampler, num_workers=num_workers,
        pin_memory=num_workers > 0, drop_last=True,
        persistent_workers=num_workers > 0,
        collate_fn=collate_fn,
    )
    val_dl = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers,
        pin_memory=num_workers > 0,
        persistent_workers=num_workers > 0,
        collate_fn=collate_fn,
    )
    if rank0:
        print(json.dumps({
            "train_gaps": len(train_ds), "val_gaps": len(val_ds),
            "steps_per_epoch": len(train_dl), "workers": train_dl.num_workers,
        }), flush=True)

    model = QCStyle(
        hidden=model_cfg.get("hidden", 160),
        heads=model_cfg.get("heads", 8),
        layers=model_cfg.get("layers", 6),
        encoder_layers=model_cfg.get("encoder_layers", 2),
        max_history=model_cfg.get("max_history", 5),
        max_future=model_cfg.get("max_future", 5),
        max_missing=model_cfg.get("max_missing", 12),
        max_lanes=model_cfg.get("max_lanes", 24),
        points_per_lane=model_cfg.get("points_per_lane", 20),
        max_neighbors=model_cfg.get("max_neighbors", 8),
        max_neighbor_states=model_cfg.get("max_neighbor_states", 10),
        num_classes=model_cfg.get("num_classes", 10),
        dropout=model_cfg.get("dropout", 0.1),
    ).to(device)
    if ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=train_cfg.get("weight_decay", 1e-4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    use_amp = bool(args.amp or train_cfg.get("amp", False))
    map_weight = float(train_cfg.get("map_loss_weight", 0.05))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and device.type == "cuda")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")

    for epoch in range(1, epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        total, count = 0.0, 0
        t_epoch = time.time()
        if rank0:
            print(json.dumps({"epoch": epoch, "event": "train_start"}), flush=True)
        for step, batch in enumerate(train_dl, 1):
            batch = move(batch, device)
            if rank0 and step == 1:
                print(json.dumps({"epoch": epoch, "event": "first_batch_loaded"}), flush=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                pred, conf = model(
                    batch["hist"], batch["hist_mask"], batch["fut"], batch["fut_mask"],
                    batch["query_t"], batch["query_mask"], batch["map"], batch["map_mask"],
                    batch["bridge"], batch["neighbors"], batch["neighbor_mask"],
                    batch["neighbor_class"], batch["class_id"],
                )
                mask = batch["gt_mask"] * batch["query_mask"]
                vehicle_mask = (batch["class_id"] <= 4).float().unsqueeze(-1)
                gt_map_d = map_distance(batch["gt"][..., :2], batch["map"], batch["map_mask"])
                pred_map_d = map_distance(pred[..., :2], batch["map"], batch["map_mask"])
                map_sup = mask * vehicle_mask * (gt_map_d < 2.0).float()
                map_term = (pred_map_d * map_sup).sum() / (map_sup.sum() + 1e-6)
                loss = (
                    masked_loss(pred, batch["gt"], mask)
                    + 0.05 * smooth_loss(pred, mask)
                    + 0.05 * accel_loss(pred, mask)
                    + map_weight * map_term
                    + 0.10 * collision_loss(
                        pred, batch["neighbor_at_query"], batch["size"], mask)
                    + 0.10 * confidence_loss(conf, pred, batch["gt"], mask)
                    + 0.10 * boundary_velocity_loss(
                        pred, batch["hist"], batch["fut"], batch["query_t"], mask)
                )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            loss_value = float(loss.detach())
            total += loss_value * pred.shape[0]
            count += pred.shape[0]
            if rank0 and (step == 1 or step % 50 == 0):
                print(json.dumps({
                    "epoch": epoch, "step": step, "steps": len(train_dl),
                    "loss": round(loss_value, 4),
                    "elapsed": round(time.time() - t_epoch, 1),
                }), flush=True)

        sched.step()
        train_loss = total / max(1, count)
        train_sec = time.time() - t_epoch

        # Validation only on rank 0; checkpoint selection uses macro per-class L2 (m).
        val_l2 = float("nan")
        val_macro = float("nan")
        val_sec = 0.0
        if rank0:
            print(json.dumps({"epoch": epoch, "event": "val_start",
                              "val_steps": len(val_dl)}), flush=True)
            t_val = time.time()
            model.eval()
            vt, vc = 0.0, 0.0
            num_classes = model_cfg.get("num_classes", 10)
            cls_sum = torch.zeros(num_classes, device=device)
            cls_cnt = torch.zeros(num_classes, device=device)
            with torch.no_grad():
                for batch in val_dl:
                    batch = move(batch, device)
                    with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                        pred, conf = model(
                            batch["hist"], batch["hist_mask"], batch["fut"], batch["fut_mask"],
                            batch["query_t"], batch["query_mask"], batch["map"], batch["map_mask"],
                            batch["bridge"], batch["neighbors"], batch["neighbor_mask"],
                            batch["neighbor_class"], batch["class_id"],
                        )
                        mask = batch["gt_mask"] * batch["query_mask"]
                        l2 = (pred[..., :2] - batch["gt"][..., :2]).pow(2).sum(-1).sqrt()
                    frame_sum = (l2 * mask).sum(dim=1).float()
                    frame_cnt = mask.sum(dim=1).float()
                    cls_sum.index_add_(0, batch["class_id"], frame_sum)
                    cls_cnt.index_add_(0, batch["class_id"], frame_cnt)
                    vt += float(frame_sum.sum())
                    vc += float(frame_cnt.sum())
            val_l2 = vt / max(1e-6, vc)
            present = cls_cnt > 0
            val_macro = float((cls_sum[present] / cls_cnt[present]).mean()) if present.any() else float("inf")
            val_sec = time.time() - t_val
            if val_macro < best:
                best = val_macro
                state = model.module.state_dict() if ddp else model.state_dict()
                torch.save({"model": state, "config": cfg, "epoch": epoch,
                            "val_l2": val_l2, "val_macro_l2": val_macro},
                           out_dir / "best.pt")
            print(json.dumps({"epoch": epoch, "train_loss": train_loss,
                              "val_l2": val_l2, "val_macro_l2": val_macro,
                              "best_macro_l2": best,
                              "train_sec": round(train_sec, 1),
                              "val_sec": round(val_sec, 1),
                              "epoch_sec": round(time.time() - t_epoch, 1),
                              "lr": sched.get_last_lr()[0]}))

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
