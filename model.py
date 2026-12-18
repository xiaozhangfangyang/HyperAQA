import math

import torch
from torch import nn
from torch.nn import functional as F

from graph import ContextFusion, GradeDecoder, LikertReadout, PairMessage, adjacent, norm, score_graph


class StageGraph(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = GradeDecoder()
        self.readout = LikertReadout()

    def forward(self, x, valid, tokens, evidence):
        return score_graph(self.decoder, self.readout, x, valid, tokens, evidence)


class HyperAQA(nn.Module):
    def __init__(self, variant, codes):
        super().__init__()
        if variant not in ("V", "VL"):
            raise ValueError("Expected V or VL")
        self.variant = variant
        self.encoder = ContextFusion()
        self.time = PairMessage()
        self.stage_id = nn.Parameter(torch.randn(3, 128) * 0.02)
        self.graph = nn.ModuleList(StageGraph() for _ in range(3))
        self.register_buffer("codes", codes, persistent=False)
        self.text = nn.Linear(768, 128, bias=False)
        self.step = nn.Embedding(7, 128, padding_idx=0)
        self.activity = nn.Linear(128, 3)
        self.slot = nn.Parameter(torch.randn(3, 128) * 0.02)
        self.phase = nn.Linear(128, 128, bias=False)
        self.key = nn.Linear(128, 128, bias=False)
        self.rule = nn.Linear(128, 128, bias=False)
        self.film = nn.Linear(1, 128, bias=False)
        self.count_head = nn.Sequential(nn.Linear(386, 64), nn.GELU(), nn.Linear(64, 1))
        self.bias = nn.Parameter(torch.full((3, 18), -2.0))
        self.register_buffer("upper", torch.tensor([2.0, 5.0, 3.0]))
        self.register_buffer("valid_rule", torch.arange(18)[None] < torch.tensor([5, 17, 18])[:, None])

    def rounds(self, x, valid, tokens):
        size = valid.sum(1, keepdim=True)
        logits = self.activity((x * valid[..., None]).sum(1) / size)
        centers = (valid.float().cumsum(1) - 0.5) / size
        lengths = torch.arange(1, 4, device=x.device)
        positions = torch.arange(3, device=x.device)
        if self.variant == "VL":
            weights = F.one_hot((tokens > 0).sum(1) - 1, 3).float()
            query = self.slot[None] + self.step(tokens)
        else:
            weights = logits.softmax(-1)
            query = self.slot[None].expand(len(x), -1, -1)
        feasible = positions[None] < lengths[:, None]
        compat = self.phase(x) @ norm(query).transpose(1, 2) / math.sqrt(128)
        distance = centers[:, None, :, None] * lengths[None, :, None, None] - (positions + 0.5)
        affinity = (compat[:, None] - 4 * distance.square()).masked_fill(
            ~feasible[None, :, None], -1e4
        )
        visits = (affinity.softmax(-1) * weights[:, :, None, None]).sum(1) * valid[..., None]
        return visits, weights @ feasible.float(), logits, visits @ norm(query)

    def observe(self, stage, x, token, valid, visits, slots, local_action):
        keys = x + local_action if stage == 1 else x
        compat = self.key(keys) @ self.rule(token).transpose(1, 2) / math.sqrt(128)
        if stage == 1:
            compat[:, :, 14:17] = compat[:, :, 14:17].masked_fill(~adjacent(valid)[..., None], -1e4)
        evidence = compat.sigmoid() * valid[..., None] * self.valid_rule[stage]
        if stage == 1:
            timing = evidence[:, :, 14:17] * slots[:, 1, None, None]
            evidence = torch.cat((evidence[:, :, :14], timing, evidence[:, :, 17:]), 2)

        result = self.graph[stage](x, valid, token, evidence)
        support = (result["joint"] * result["probability"][:, None, None]).sum(-1) * 16

        def pool(h):
            mass = h.sum(1)
            attention = h / mass[:, None].clamp_min(1e-6)
            z = attention.transpose(1, 2) @ x
            codes = token[:, :h.size(-1)]
            stats = torch.stack((torch.log1p(mass), attention.square().sum(1)), -1)
            features = torch.cat((z, codes, z * codes, stats), -1)
            return self.count_head(features).squeeze(-1) + self.bias[stage, :h.size(-1)]

        count = pool(support).sigmoid() * self.valid_rule[stage]
        if stage == 1:
            local = torch.stack([pool(support[:, :, :14] * w) for w in visits.split(1, -1)], 1)
            prob = local.sigmoid() * slots[..., None]
            timing = count[:, 14:17] * slots[:, 1:].sum(1, keepdim=True)
            count = torch.cat((prob.sum(1), timing), 1)
            result.update(round_logits=local, occurrence=prob)
        result["counts"] = count
        return result

    def forward(self, foreground, global_features, valid_mask, dd, tokens=None, action_features=None):
        batch, _, steps, _ = foreground.shape
        mask = valid_mask.flatten(0, 1)
        x = self.encoder(foreground.flatten(0, 1), global_features.flatten(0, 1), mask)
        x = (x + self.time(x, mask)).reshape(batch, 3, steps, 128)
        x = (x + self.stage_id[None, :, None]) * valid_mask[..., None]
        visits, slots, logits, local = self.rounds(x[:, 1], valid_mask[:, 1], tokens)
        codes = norm(self.text(F.normalize(self.codes, dim=-1)))
        context, gate = 0.0, 1.0
        if self.variant == "VL":
            context = 0.2 * norm(self.text(F.normalize(action_features, dim=-1)))[:, None]
            gate = 1.0 + 0.2 * self.film((dd - 3.5)[:, None]).tanh()[:, None]
        outputs = []
        for s in range(3):
            token = (codes[s][None].expand(batch, -1, -1) + context) * gate
            outputs.append(self.observe(s, x[:, s], token, valid_mask[:, s], visits, slots, local))

        stage = torch.stack([o["value"] for o in outputs], 1) * self.upper
        execution = stage.sum(-1)
        air, form, landing = [o["counts"] for o in outputs]
        counts = torch.cat((air[:, :5], form[:, :14], landing, form[:, 14:]), 1)
        return dict(
            stage=stage, execution=execution, final_with_dd=3 * execution * dd,
            counts40=counts, occurrence=outputs[1]["occurrence"],
            round_logits=outputs[1]["round_logits"], round_count_logits=logits,
            fine=torch.stack([o["probability"] for o in outputs], 1),
            routes=torch.stack([o["routes"] for o in outputs], 1),
        )
