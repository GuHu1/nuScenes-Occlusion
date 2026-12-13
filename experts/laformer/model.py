"""Lightweight history-only LAFormer-style terminal extrapolator.

The model predicts six future frames from five history frames. It uses a
constant-velocity baseline and learns a residual correction.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

CLASS_TO_ID = {
    "car": 0, "truck": 1, "bus": 2, "trailer": 3, "construction_vehicle": 4,
    "pedestrian": 5, "motorcycle": 6, "bicycle": 7, "traffic_cone": 8, "barrier": 9,
}


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim=None, layers=2):
        super().__init__()
        out_dim = out_dim or hidden
        seq = []
        last = in_dim
        for _ in range(layers):
            seq += [nn.Linear(last, hidden), nn.SiLU()]
            last = hidden
        seq += [nn.Linear(last, out_dim)]
        self.net = nn.Sequential(*seq)

    def forward(self, x):
        return self.net(x)


class FourierEmbedding(nn.Module):
    def __init__(self, input_dim, hidden, num_freq_bands=8):
        super().__init__()
        self.register_buffer("freqs", 2.0 ** torch.arange(num_freq_bands).float() * math.pi)
        self.net = MLP(input_dim * (1 + 2 * num_freq_bands), hidden, hidden)

    def forward(self, x):
        args = x.unsqueeze(-1) * self.freqs
        feat = torch.cat([
            x,
            torch.sin(args).reshape(*x.shape[:-1], -1),
            torch.cos(args).reshape(*x.shape[:-1], -1),
        ], dim=-1)
        return self.net(feat)


class TimeEncoding(nn.Module):
    def __init__(self, hidden, num_freqs=16):
        super().__init__()
        wavelengths = torch.logspace(math.log10(0.5), math.log10(64.0), num_freqs)
        self.register_buffer("freqs", 2.0 * math.pi / wavelengths)
        self.net = MLP(1 + 2 * num_freqs, hidden, hidden)

    def forward(self, t):
        t = t.unsqueeze(-1)
        args = t * self.freqs
        return self.net(torch.cat([t, torch.sin(args), torch.cos(args)], dim=-1))


def _yaw_from_cos_sin(c, s):
    return torch.atan2(s, c)


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class LAFormerLite(nn.Module):
    def __init__(self, hidden=128, heads=4, layers=3, encoder_layers=2,
                 history_frames=5, horizon=6, num_classes=10, dropout=0.1):
        super().__init__()
        self.history_frames = history_frames
        self.horizon = horizon
        self.state_embed = FourierEmbedding(4, hidden, num_freq_bands=8)
        self.heading_embed = MLP(2, hidden, hidden)
        self.time_embed = TimeEncoding(hidden)
        self.query_time_embed = TimeEncoding(hidden)
        self.class_embed = nn.Embedding(num_classes, hidden)
        self.query_base = nn.Parameter(torch.zeros(1, 1, hidden))
        context_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=hidden * 4,
            dropout=dropout, activation="gelu", batch_first=True)
        self.context = nn.TransformerEncoder(context_layer, num_layers=max(1, encoder_layers))
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=hidden * 4,
            dropout=dropout, activation="gelu", batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=layers)
        self.out = MLP(hidden, hidden, 4)

    def forward(self, hist, hist_mask, query_t, query_mask, class_id):
        b, h, _ = hist.shape
        device = hist.device
        cls = self.class_embed(class_id)
        hist_tok = (
            self.state_embed(hist[..., [0, 1, 4, 5]])
            + self.heading_embed(hist[..., 2:4])
            + self.time_embed(hist[..., 6])
            + cls[:, None, :]
        )
        hist_tok = self.context(hist_tok, src_key_padding_mask=hist_mask < 0.5)

        q = (
            self.query_time_embed(query_t)
            + self.query_base
            + cls[:, None, :]
        )
        dec = self.decoder(q, hist_tok, tgt_key_padding_mask=query_mask < 0.5,
                           memory_key_padding_mask=hist_mask < 0.5)
        raw = self.out(dec)

        counts = hist_mask.sum(dim=-1)
        last_idx = torch.full((b,), h - 1, dtype=torch.long, device=device)
        prev_idx = (h - counts.clamp(max=2.0)).long()
        last = torch.gather(hist, 1, last_idx[:, None, None].expand(-1, 1, 7)).squeeze(1)
        prev = torch.gather(hist, 1, prev_idx[:, None, None].expand(-1, 1, 7)).squeeze(1)
        last_yaw = _yaw_from_cos_sin(last[:, 2], last[:, 3])
        prev_yaw = _yaw_from_cos_sin(prev[:, 2], prev[:, 3])
        dt_hist = (last[:, 6] - prev[:, 6]).clamp_min(1e-3)
        omega = _wrap(last_yaw - prev_yaw) / dt_hist

        base_x = (last[:, 0:1] + last[:, 4:5] * query_t).unsqueeze(-1)
        base_y = (last[:, 1:2] + last[:, 5:6] * query_t).unsqueeze(-1)
        base_yaw = (last_yaw[:, None] + omega[:, None] * query_t).unsqueeze(-1)

        x = base_x + raw[..., 0:1]
        y = base_y + raw[..., 1:2]
        yaw = base_yaw + raw[..., 2:3]
        pred = torch.cat([x, y, torch.cos(yaw), torch.sin(yaw)], dim=-1)
        conf = torch.sigmoid(raw[..., 3])
        return pred, conf
