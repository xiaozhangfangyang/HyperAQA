import math

import torch
from torch import nn
from torch.nn import functional as F


def norm(x):
    return F.layer_norm(x, (x.size(-1),))


def adjacent(mask):
    return mask & F.pad(mask[:, :-1], (1, 0), value=False)


class ContextFusion(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.fg = nn.Linear(1024, 128)
        self.global_proj = nn.Linear(1024, 128)
        self.types = nn.Parameter(torch.randn(3, 128) * 0.02)
        layer = nn.TransformerEncoderLayer(
            128, 1, 384, dropout, activation="relu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, 2, norm=nn.LayerNorm(128), enable_nested_tensor=False
        )

    @staticmethod
    def _position(x):
        n, d = x.shape[1:]
        t = torch.arange(n, device=x.device, dtype=x.dtype).unsqueeze(1)
        freq = torch.arange(0, d, 2, device=x.device, dtype=x.dtype)
        angle = t * torch.exp(freq * (-math.log(10000.0) / d))
        return x + torch.stack((angle.sin(), angle.cos()), -1).flatten(1)

    def forward(self, fg, global_features, valid):
        x = self._position(self.fg(fg)) + self.types[0]
        scene = self._position(self.global_proj(global_features)) + self.types[1]
        x = torch.cat((x, scene), 1)
        mask = torch.cat((valid, valid), 1)
        x = self.encoder(x, src_key_padding_mask=~mask)
        local, scene = x.chunk(2, dim=1)
        x = (local + scene) * 0.5
        return x.masked_fill(~valid.unsqueeze(-1), 0)


class PairMessage(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 128, bias=False))

    def forward(self, x, valid):
        prev = F.pad(x[:, :-1], (0, 0, 1, 0))
        return self.net(torch.cat((x, x - prev), -1)) * adjacent(valid)[..., None]


class GradeLayer(nn.Module):
    def __init__(self, with_rules, feedback, dropout):
        super().__init__()
        if with_rules:
            self.clip = nn.Linear(128, 128, bias=False)
            self.rule = nn.Linear(128, 128, bias=False)
        self.query = nn.Linear(128, 128, bias=False)
        self.direct = nn.Linear(128, 128, bias=False)
        self.update = nn.Sequential(
            nn.Linear(512 if with_rules else 256, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 128),
        )
        self.norm = nn.LayerNorm(128)
        if feedback:
            self.feedback = nn.Linear(128, 128, bias=False)


class GradeDecoder(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.prototype = nn.Parameter(torch.randn(16, 128) * 0.02)
        self.coarse_proto = nn.Parameter(torch.randn(4, 128) * 0.02)
        self.layers = nn.ModuleList([
            GradeLayer(False, True, dropout),
            GradeLayer(True, False, dropout),
        ])
        self.register_buffer("parent", self._interpolate(16, 4))
        self.register_buffer("lift", self._interpolate(4, 16))

    @staticmethod
    def _interpolate(n, m):
        pos = torch.linspace(0, m - 1, n)
        return (1 - (pos[:, None] - torch.arange(m)).abs()).clamp_min(0)


class LikertReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(16, 128))
        nn.init.xavier_uniform_(self.weight)
        self.bias = nn.Parameter(torch.zeros(16))
        self.register_buffer("values", torch.linspace(0, 1, 16))

    def forward(self, edges, prior):
        logits = (edges * self.weight).sum(-1) + self.bias
        p = F.logsigmoid(logits).softmax(-1)
        p = (p.clamp_min(1e-18).log() + 0.5 * prior).softmax(-1)
        return (p * self.values).sum(-1), p


def score_graph(decoder, readout, video, mask, rules, evidence):
    coarse, fine = decoder.layers
    base = decoder.coarse_proto.expand(len(video), -1, -1)
    scale = math.sqrt(video.size(-1))
    logits = coarse.direct(video) @ coarse.query(norm(base)).transpose(1, 2) / scale
    incidence = logits.softmax(-1) * mask[..., None]
    support = incidence.sum(1)
    mass = support / support.sum(-1, keepdim=True).clamp_min(1e-8)
    pooled = (incidence.transpose(1, 2) @ video) / support.clamp_min(1e-6)[..., None]
    groups = coarse.norm(base + coarse.update(torch.cat((base, pooled), -1)))
    x = video + incidence @ coarse.feedback(groups)

    anchors = norm(norm(decoder.prototype)[None] + decoder.parent @ groups)
    query = fine.query(anchors).transpose(1, 2) / scale
    prior = (0.1 + 0.9 * len(decoder.coarse_proto) * (mass @ decoder.parent.T)).log()
    visual = (fine.direct(x) @ query + prior[:, None]).softmax(-1) * mask[..., None]
    clips = fine.clip(x).unsqueeze(2)
    tokens = fine.rule(rules).unsqueeze(1)
    pairs = clips * tokens
    affinity = (clips + tokens + pairs) / math.sqrt(3)
    logits = (affinity.flatten(1, 2) @ query).reshape(*evidence.shape, -1)
    joint = evidence[..., None] * (logits + prior[:, None, None]).softmax(-1)
    shared = joint.sum(2)
    visual = (visual + shared) / (1 + shared)
    reasons = joint.sum(1)
    membership = torch.cat((visual, reasons), 1)
    messages = [
        visual.transpose(1, 2) @ x,
        reasons.transpose(1, 2) @ rules,
        joint.flatten(1, 2).transpose(1, 2) @ pairs.flatten(1, 2),
    ]

    total = membership.sum(1)
    degree = total.clamp_min(1)[..., None]
    message = torch.cat([anchors] + [m / degree for m in messages], -1)
    edges = fine.norm(anchors + fine.update(message))
    value, probability = readout(edges, prior)
    distribution = total / total.sum(-1, keepdim=True).clamp_min(1e-8)
    routes = torch.stack((mass @ decoder.lift, distribution), 1)
    return dict(value=value, probability=probability, routes=routes, joint=joint)


def grade_targets(stage, upper, count=16):
    values = stage / upper
    if not ((values >= 0) & (values <= 1.00001)).all():
        raise ValueError("Score outside the grade range")
    offset = values.clamp(0, 1).unsqueeze(-1) * (count - 1)
    grid = torch.arange(count, device=stage.device, dtype=stage.dtype)
    return (1 - (offset - grid).abs()).clamp_min(0)


def route_loss(routes, target):
    gap = (routes - target.unsqueeze(2)).cumsum(-1)[..., :-1]
    return gap.square().sum(-1).mean(-1).mean() * (3.0 / (target.size(-1) - 1))
