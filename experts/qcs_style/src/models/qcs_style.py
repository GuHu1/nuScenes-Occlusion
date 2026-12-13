"""QCNet-style bidirectional masked completion with endpoint residual.

This version keeps the task-specific endpoint residual but adopts the useful
parts of QCNet: Fourier features, lane-level map tokens with relative
geometry attention, agent-level neighbor tokens, and a query-centric decoder.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_mask(mask):
    """Ensure each row has at least one valid key to avoid all-masked softmax."""
    safe = mask.clone()
    empty = safe.sum(dim=-1) == 0
    if empty.any():
        safe[empty, 0] = 1.0
    return safe, empty


def _unit_heading(heading, valid):
    default = torch.tensor([1.0, 0.0], device=heading.device).view(1, 1, 2)
    norm = heading.norm(dim=-1, keepdim=True)
    heading = torch.where(norm < 0.5, default, heading / norm.clamp_min(1e-6))
    return heading * valid[..., None]


def _pairwise_geometry(pos, heading, mask):
    # pos / heading: [B, N, 2], mask: [B, N] -> [B, N, N, 3]
    rel = pos[:, :, None, :] - pos[:, None, :, :]
    dist = rel.norm(dim=-1)
    hi = heading[:, :, None, :]
    cross = hi[..., 0] * rel[..., 1] - hi[..., 1] * rel[..., 0]
    dot = (hi * rel).sum(dim=-1)
    angle = torch.atan2(cross, dot)
    hj = heading[:, None, :, :]
    h_cross = hi[..., 0] * hj[..., 1] - hi[..., 1] * hj[..., 0]
    h_dot = (hi * hj).sum(dim=-1)
    heading_diff = torch.atan2(h_cross, h_dot)
    feat = torch.stack([dist, angle, heading_diff], dim=-1)
    valid = mask[:, :, None] * mask[:, None, :]
    return feat * valid[..., None]


def _cross_geometry(target_pos, target_heading, context_pos, context_heading,
                    target_mask, context_mask):
    # [B, N, 2], [B, N, 2], [B, M, 2], [B, M, 2] -> [B, N, M, 3]
    rel = target_pos[:, :, None, :] - context_pos[:, None, :, :]
    dist = rel.norm(dim=-1)
    hi = target_heading[:, :, None, :]
    cross = hi[..., 0] * rel[..., 1] - hi[..., 1] * rel[..., 0]
    dot = (hi * rel).sum(dim=-1)
    angle = torch.atan2(cross, dot)
    hj = context_heading[:, None, :, :]
    h_cross = hi[..., 0] * hj[..., 1] - hi[..., 1] * hj[..., 0]
    h_dot = (hi * hj).sum(dim=-1)
    heading_diff = torch.atan2(h_cross, h_dot)
    feat = torch.stack([dist, angle, heading_diff], dim=-1)
    valid = target_mask[:, :, None] * context_mask[:, None, :]
    return feat * valid[..., None]


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim=None, layers=2):
        super().__init__()
        out_dim = out_dim or hidden
        mods = []
        last = in_dim
        for _ in range(layers):
            mods += [nn.Linear(last, hidden), nn.SiLU()]
            last = hidden
        mods += [nn.Linear(last, out_dim)]
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)


class FourierEmbedding(nn.Module):
    """Sinusoidal features for continuous geometry, followed by an MLP."""

    def __init__(self, input_dim, hidden, num_freq_bands=8):
        super().__init__()
        freqs = 2.0 ** torch.arange(num_freq_bands).float() * math.pi
        self.register_buffer("freqs", freqs)
        in_dim = input_dim * (1 + 2 * num_freq_bands)
        self.net = MLP(in_dim, hidden, hidden)

    def forward(self, x):
        args = x.unsqueeze(-1) * self.freqs
        feat = torch.cat([
            x,
            torch.sin(args).reshape(*x.shape[:-1], -1),
            torch.cos(args).reshape(*x.shape[:-1], -1),
        ], dim=-1)
        return self.net(feat)


class TimeEncoding(nn.Module):
    """Sinusoidal time features followed by a small MLP."""

    def __init__(self, hidden, num_freqs=16, min_wavelength=0.5, max_wavelength=64.0):
        super().__init__()
        wavelengths = torch.logspace(
            math.log10(min_wavelength), math.log10(max_wavelength), num_freqs)
        self.register_buffer("freqs", 2.0 * math.pi / wavelengths)
        self.net = MLP(1 + 2 * num_freqs, hidden, hidden)

    def forward(self, t):
        t = t.unsqueeze(-1)
        args = t * self.freqs
        feat = torch.cat([t, torch.sin(args), torch.cos(args)], dim=-1)
        return self.net(feat)


class RelativeAttention(nn.Module):
    """Dense self-attention with relative-geometry bias."""

    def __init__(self, hidden, heads, rel_dim=3, dropout=0.1):
        super().__init__()
        assert hidden % heads == 0
        self.heads = heads
        self.head_dim = hidden // heads
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, hidden)
        self.rel = nn.Sequential(
            FourierEmbedding(rel_dim, hidden, num_freq_bands=8),
            nn.Linear(hidden, heads),
        )
        self.out = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(
            nn.Linear(hidden, hidden * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden),
        )

    def forward(self, x, rel_feat, key_mask=None, query_mask=None):
        b, n, h = x.shape
        q = self.q(x).view(b, n, self.heads, self.head_dim)
        k = self.k(x).view(b, n, self.heads, self.head_dim)
        v = self.v(x).view(b, n, self.heads, self.head_dim)
        logits = torch.einsum("bnhd,bmhd->bhnm", q, k) / math.sqrt(self.head_dim)
        logits = logits + self.rel(rel_feat).permute(0, 3, 1, 2)
        if key_mask is not None:
            logits = logits.masked_fill(
                key_mask[:, None, None, :] < 0.5, torch.finfo(logits.dtype).min)
        attn = self.drop(torch.softmax(logits, dim=-1))
        out = torch.einsum("bhnm,bmhd->bnhd", attn, v).reshape(b, n, h)
        x = self.norm1(x + self.drop(self.out(out)))
        x = self.norm2(x + self.drop(self.ff(x)))
        if query_mask is not None:
            x = x * query_mask[..., None]
        return x


class CrossAttention(nn.Module):
    """Standard query-to-context attention."""

    def __init__(self, hidden, heads, dropout=0.1):
        super().__init__()
        assert hidden % heads == 0
        self.heads = heads
        self.head_dim = hidden // heads
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(
            nn.Linear(hidden, hidden * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden),
        )

    def forward(self, x, context, context_mask, query_mask=None):
        b, n, h = x.shape
        m = context.shape[1]
        q = self.q(x).view(b, n, self.heads, self.head_dim)
        k = self.k(context).view(b, m, self.heads, self.head_dim)
        v = self.v(context).view(b, m, self.heads, self.head_dim)
        logits = torch.einsum("bnhd,bmhd->bhnm", q, k) / math.sqrt(self.head_dim)
        logits = logits.masked_fill(
            context_mask[:, None, None, :] < 0.5, torch.finfo(logits.dtype).min)
        attn = self.drop(torch.softmax(logits, dim=-1))
        out = torch.einsum("bhnm,bmhd->bnhd", attn, v).reshape(b, n, h)
        x = self.norm1(x + self.drop(self.out(out)))
        x = self.norm2(x + self.drop(self.ff(x)))
        if query_mask is not None:
            x = x * query_mask[..., None]
        return x


class RelativeCrossAttention(nn.Module):
    """Query-to-context attention with relative-geometry bias."""

    def __init__(self, hidden, heads, rel_dim=3, dropout=0.1):
        super().__init__()
        assert hidden % heads == 0
        self.heads = heads
        self.head_dim = hidden // heads
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, hidden)
        self.rel = nn.Sequential(
            FourierEmbedding(rel_dim, hidden, num_freq_bands=8),
            nn.Linear(hidden, heads),
        )
        self.out = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(
            nn.Linear(hidden, hidden * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden),
        )

    def forward(self, x, context, rel_feat, context_mask,
                query_mask=None, has_context=None):
        b, n, h = x.shape
        m = context.shape[1]
        q = self.q(x).view(b, n, self.heads, self.head_dim)
        k = self.k(context).view(b, m, self.heads, self.head_dim)
        v = self.v(context).view(b, m, self.heads, self.head_dim)
        logits = torch.einsum("bnhd,bmhd->bhnm", q, k) / math.sqrt(self.head_dim)
        logits = logits + self.rel(rel_feat).permute(0, 3, 1, 2)
        logits = logits.masked_fill(
            context_mask[:, None, None, :] < 0.5, torch.finfo(logits.dtype).min)
        attn = self.drop(torch.softmax(logits, dim=-1))
        delta = self.out(torch.einsum("bhnm,bmhd->bnhd", attn, v).reshape(b, n, h))
        if has_context is not None:
            delta = delta * has_context[:, None, None]
        x = self.norm1(x + self.drop(delta))
        x = self.norm2(x + self.drop(self.ff(x)))
        if query_mask is not None:
            x = x * query_mask[..., None]
        return x


class LaneEncoder(nn.Module):
    """Encode each lane polyline into one token, then run lane-lane attention."""

    def __init__(self, hidden, heads, layers, max_lanes, points_per_lane, dropout=0.1):
        super().__init__()
        self.point_embed = FourierEmbedding(4, hidden, num_freq_bands=8)
        self.point_pos = nn.Embedding(points_per_lane, hidden)
        point_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=hidden * 4,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.point_encoder = nn.TransformerEncoder(point_layer, num_layers=1)
        self.pool = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.lane_pos = nn.Embedding(max_lanes, hidden)
        self.rel_layers = nn.ModuleList([
            RelativeAttention(hidden, heads, rel_dim=3, dropout=dropout)
            for _ in range(layers)
        ])

    def forward(self, map_pts, map_mask):
        b, l, p, _ = map_pts.shape
        flat_pts = map_pts.reshape(b * l, p, 4)
        flat_mask = map_mask.reshape(b * l, p)
        safe_pts, empty_pts = _safe_mask(flat_mask)
        x = self.point_embed(flat_pts) + self.point_pos.weight[:p][None]
        x = self.point_encoder(x, src_key_padding_mask=safe_pts < 0.5)
        score = self.pool(x).squeeze(-1)
        score = score.masked_fill(safe_pts < 0.5, torch.finfo(score.dtype).min)
        weight = torch.softmax(score, dim=-1)
        lane = (x * weight[..., None]).sum(dim=1).reshape(b, l, -1)
        lane = lane + self.lane_pos.weight[:l][None]
        lane = lane * (~empty_pts).reshape(b, l, 1).float()

        m = map_mask[..., None]
        center = (map_pts[..., :2] * m).sum(dim=2) / m.sum(dim=2).clamp_min(1.0)
        direction = (map_pts[..., 2:4] * m).sum(dim=2)
        lane_valid = (m.sum(dim=2) > 0).squeeze(-1).float()
        direction = _unit_heading(direction, lane_valid)
        lane_mask = (map_mask.sum(dim=-1) > 0).float()
        safe_lane, _ = _safe_mask(lane_mask)
        rel = _pairwise_geometry(center, direction, lane_mask)
        for layer in self.rel_layers:
            lane = layer(lane, rel, key_mask=safe_lane, query_mask=lane_mask)
        return lane * lane_mask[..., None], center, direction, lane_mask


class AgentEncoder(nn.Module):
    """Encode each neighbor's history into one token, then run agent-agent attention."""

    def __init__(self, hidden, heads, layers, max_neighbors, max_neighbor_states,
                 num_classes, dropout=0.1):
        super().__init__()
        self.state_embed = FourierEmbedding(4, hidden, num_freq_bands=8)
        self.heading_embed = MLP(2, hidden, hidden)
        self.time_embed = TimeEncoding(hidden)
        self.class_embed = nn.Embedding(num_classes, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=hidden * 4,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.temporal = nn.TransformerEncoder(layer, num_layers=1)
        self.pool = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.rel_layers = nn.ModuleList([
            RelativeAttention(hidden, heads, rel_dim=3, dropout=dropout)
            for _ in range(layers)
        ])

    def forward(self, neighbors, neighbor_mask, neighbor_class):
        b, n, s, _ = neighbors.shape
        flat = neighbors.reshape(b * n, s, 7)
        flat_mask = neighbor_mask.reshape(b * n, s)
        safe, empty = _safe_mask(flat_mask)
        x = (
            self.state_embed(flat[..., [0, 1, 4, 5]])
            + self.heading_embed(flat[..., 2:4])
            + self.time_embed(flat[..., 6])
        )
        cls = self.class_embed(
            neighbor_class.clamp(0, self.class_embed.num_embeddings - 1))
        x = x + cls[:, :, None, :].reshape(b * n, 1, -1)
        x = self.temporal(x, src_key_padding_mask=safe < 0.5)
        score = self.pool(x).squeeze(-1)
        score = score.masked_fill(safe < 0.5, torch.finfo(score.dtype).min)
        weight = torch.softmax(score, dim=-1)
        agent = (x * weight[..., None]).sum(dim=1).reshape(b, n, -1)
        agent = agent * (~empty).reshape(b, n, 1).float()

        counts = neighbor_mask.sum(dim=-1)
        last_idx = (counts.clamp_min(1.0) - 1).long()
        gather_idx = last_idx[..., None, None].expand(-1, -1, 1, 7)
        last = torch.gather(neighbors, 2, gather_idx).squeeze(2)
        agent_mask = (counts > 0).float()
        pos = last[..., :2] * agent_mask[..., None]
        heading = _unit_heading(last[..., 2:4], agent_mask)
        safe_agent, _ = _safe_mask(agent_mask)
        rel = _pairwise_geometry(pos, heading, agent_mask)
        for layer in self.rel_layers:
            agent = layer(agent, rel, key_mask=safe_agent, query_mask=agent_mask)
        return agent * agent_mask[..., None], pos, heading, agent_mask


class QueryDecoderLayer(nn.Module):
    def __init__(self, hidden, heads, dropout=0.1):
        super().__init__()
        self.self_attn = RelativeAttention(hidden, heads, rel_dim=3, dropout=dropout)
        self.hist_attn = CrossAttention(hidden, heads, dropout=dropout)
        self.map_attn = RelativeCrossAttention(hidden, heads, rel_dim=3, dropout=dropout)
        self.agent_attn = RelativeCrossAttention(hidden, heads, rel_dim=3, dropout=dropout)

    def forward(self, q, q_pos, q_heading, q_mask, context, context_mask,
                lane, lane_pos, lane_heading, lane_mask,
                agent, agent_pos, agent_heading, agent_mask):
        safe_q, _ = _safe_mask(q_mask)
        q = self.self_attn(
            q, _pairwise_geometry(q_pos, q_heading, q_mask),
            key_mask=safe_q, query_mask=q_mask)
        q = self.hist_attn(q, context, context_mask, query_mask=q_mask)

        safe_lane, _ = _safe_mask(lane_mask)
        lane_rel = _cross_geometry(
            q_pos, q_heading, lane_pos, lane_heading, q_mask, lane_mask)
        q = self.map_attn(
            q, lane, lane_rel, safe_lane, query_mask=q_mask,
            has_context=(lane_mask.sum(dim=-1) > 0).float())

        safe_agent, _ = _safe_mask(agent_mask)
        agent_rel = _cross_geometry(
            q_pos, q_heading, agent_pos, agent_heading, q_mask, agent_mask)
        q = self.agent_attn(
            q, agent, agent_rel, safe_agent, query_mask=q_mask,
            has_context=(agent_mask.sum(dim=-1) > 0).float())
        return q


class QCStyle(nn.Module):
    def __init__(self, hidden=160, heads=8, layers=6, encoder_layers=2,
                 max_history=5, max_future=5,
                 max_missing=12, max_lanes=24, points_per_lane=20,
                 max_neighbors=8, max_neighbor_states=10,
                 num_classes=10, dropout=0.1):
        super().__init__()
        self.hidden = hidden
        self.max_missing = max_missing

        self.state_embed = FourierEmbedding(4, hidden, num_freq_bands=8)
        self.state_heading = MLP(2, hidden, hidden)
        self.time_embed = TimeEncoding(hidden)
        self.query_time_embed = TimeEncoding(hidden)
        self.class_embed = nn.Embedding(num_classes, hidden)
        self.query_base = nn.Parameter(torch.zeros(1, 1, hidden))
        # history / future / map / neighbor / query
        self.type_embed = nn.Embedding(5, hidden)

        context_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=hidden * 4,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.context_encoder = nn.TransformerEncoder(
            context_layer, num_layers=max(1, encoder_layers))

        self.lane_encoder = LaneEncoder(
            hidden, heads, max(1, encoder_layers), max_lanes, points_per_lane, dropout)
        self.agent_encoder = AgentEncoder(
            hidden, heads, max(1, encoder_layers), max_neighbors,
            max_neighbor_states, num_classes, dropout)

        self.decoder_layers = nn.ModuleList([
            QueryDecoderLayer(hidden, heads, dropout) for _ in range(layers)
        ])
        self.out = MLP(hidden, hidden, 4)  # dx, dy, dyaw, conf_logit

    def forward(self, hist, hist_mask, fut, fut_mask, query_t, query_mask,
                map_pts, map_mask, bridge, neighbors, neighbor_mask,
                neighbor_class, class_id):
        b, h, _ = hist.shape
        device = hist.device

        hist_tok = (
            self.state_embed(hist[..., [0, 1, 4, 5]])
            + self.state_heading(hist[..., 2:4])
            + self.time_embed(hist[..., 6])
            + self.type_embed(torch.zeros(h, dtype=torch.long, device=device))[None]
        )
        fut_tok = (
            self.state_embed(fut[..., [0, 1, 4, 5]])
            + self.state_heading(fut[..., 2:4])
            + self.time_embed(fut[..., 6])
            + self.type_embed(torch.ones(fut.shape[1], dtype=torch.long, device=device))[None]
        )
        context = torch.cat([hist_tok, fut_tok], dim=1)
        context_mask = torch.cat([hist_mask, fut_mask], dim=1)
        safe_context, _ = _safe_mask(context_mask)
        context = self.context_encoder(
            context, src_key_padding_mask=safe_context < 0.5)

        lane, lane_pos, lane_heading, lane_mask = self.lane_encoder(map_pts, map_mask)
        lane = lane + self.type_embed.weight[2].view(1, 1, -1)
        agent, agent_pos, agent_heading, agent_mask = self.agent_encoder(
            neighbors, neighbor_mask, neighbor_class)
        agent = agent + self.type_embed.weight[3].view(1, 1, -1)

        cls = self.class_embed(class_id)[:, None, :]
        q = (
            self.query_time_embed(query_t)
            + self.query_base
            + cls
            + self.type_embed.weight[4].view(1, 1, -1)
        )
        q_pos = bridge[..., :2]
        q_heading = torch.stack(
            [torch.cos(bridge[..., 2]), torch.sin(bridge[..., 2])], dim=-1)

        for layer in self.decoder_layers:
            q = layer(
                q, q_pos, q_heading, query_mask,
                context, safe_context,
                lane, lane_pos, lane_heading, lane_mask,
                agent, agent_pos, agent_heading, agent_mask,
            )

        raw = self.out(q)
        delta_xy = raw[..., :2]
        delta_yaw = raw[..., 2:3]
        conf_logit = raw[..., 3:4]

        # Residual vanishes toward both gap boundaries.
        end_dt = fut[:, 0, 6].unsqueeze(-1)
        end_dt = torch.where(
            end_dt <= 1e-3,
            query_t.max(dim=1, keepdim=True).values + 0.5,
            end_dt,
        )
        u = torch.clamp(query_t / end_dt, 0.0, 1.0)
        scale = torch.sin(math.pi * u).unsqueeze(-1)

        pred_xy = bridge[..., :2] + delta_xy * scale
        pred_yaw = bridge[..., 2:3] + delta_yaw * scale
        pred = torch.cat(
            [pred_xy, torch.cos(pred_yaw), torch.sin(pred_yaw)], dim=-1)
        conf = torch.sigmoid(conf_logit).squeeze(-1)
        return pred, conf
