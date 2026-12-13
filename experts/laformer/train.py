#!/usr/bin/env python3
"""Train the lightweight LAFormer terminal expert."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experts.laformer.dataset import TerminalDataset
from experts.laformer.model import LAFormerLite


def load_config(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def masked_loss(pred, conf, gt, mask):
    m = mask.unsqueeze(-1)
    xy = (F.smooth_l1_loss(pred[..., :2], gt[..., :2], reduction="none") * m).sum() / (m.sum() * 2 + 1e-6)
    cos = (1.0 - (pred[..., 2:] * gt[..., 2:]).sum(-1, keepdim=True)) * m
    err = torch.linalg.norm(pred[..., :2] - gt[..., :2], dim=-1).detach()
    conf_target = torch.exp(-err)
    bce = F.binary_cross_entropy(conf.clamp(1e-4, 1.0 - 1e-4), conf_target, reduction="none")
    conf_loss = (bce * mask).sum() / (mask.sum() + 1e-6)
    return xy + 0.5 * cos.sum() / (m.sum() + 1e-6) + 0.1 * conf_loss


def run_epoch(model, dl, device, opt=None):
    total, count = 0.0, 0
    model.train(opt is not None)
    for batch in dl:
        hist = batch["hist"].to(device)
        hm = batch["hist_mask"].to(device)
        qt = batch["query_t"].to(device)
        qm = batch["query_mask"].to(device)
        gt = batch["gt"].to(device)
        gm = batch["gt_mask"].to(device)
        cid = batch["class_id"].to(device)
        pred, conf = model(hist, hm, qt, qm, cid)
        loss = masked_loss(pred, conf, gt, gm)
        if opt is not None:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        total += float(loss.detach()) * pred.shape[0]
        count += pred.shape[0]
    return total / max(1, count)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="experts/laformer/configs/laformer.yaml")
    p.add_argument("--train", default="experts/laformer/data/laformer_terminal_train.json")
    p.add_argument("--val", default="experts/laformer/data/laformer_terminal_val.json")
    p.add_argument("--out-dir", default="experts/laformer/outputs")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    cfg = load_config(args.config)
    mc = cfg.get("model", {})
    tc = cfg.get("train", {})
    epochs = args.epochs or tc.get("epochs", 30)
    batch = args.batch_size or tc.get("batch_size", 128)
    lr = args.lr or tc.get("lr", 3e-4)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    train_ds = TerminalDataset(args.train, mc.get("history_frames", 5), mc.get("horizon", 6))
    val_ds = TerminalDataset(args.val, mc.get("history_frames", 5), mc.get("horizon", 6))
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=tc.get("num_workers", 4))
    val_dl = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=tc.get("num_workers", 4))

    model = LAFormerLite(
        hidden=mc.get("hidden", 128),
        heads=mc.get("heads", 4),
        layers=mc.get("layers", 3),
        encoder_layers=mc.get("encoder_layers", 2),
        history_frames=mc.get("history_frames", 5),
        horizon=mc.get("horizon", 6),
        num_classes=mc.get("num_classes", 10),
        dropout=mc.get("dropout", 0.1),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tc.get("weight_decay", 1e-4))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        tr = run_epoch(model, train_dl, device, opt)
        va = run_epoch(model, val_dl, device, None)
        print(json.dumps({"epoch": epoch, "train": tr, "val": va}), flush=True)
        if va < best:
            best = va
            torch.save({"model": model.state_dict(), "config": cfg}, out / "best.pt")
    print(f"best val {best:.4f}, checkpoint {out / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
