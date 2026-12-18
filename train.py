import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from fineskiing import DATA, FineSkiing
from graph import grade_targets, route_loss
from model import HyperAQA


def objective(out, y):
    stage = y["stage_scores"].float()
    target = grade_targets(stage, stage.new_tensor([2, 5, 3]))
    weights = stage.new_tensor([2, 1.5, 1])
    error = (out["stage"] - stage).square()
    cdf = (out["fine"] - target).cumsum(-1)[..., :-1]
    loss = (error * weights).mean() + 0.2 * cdf.square().sum(-1).mean()
    loss = loss + route_loss(out["routes"], target)
    loss = loss + 0.25 * F.mse_loss(out["execution"], y["execution_10"].float())
    loss = loss + 0.25 * F.mse_loss(out["final_with_dd"] / 10, y["score"].float() / 10)

    length = y["round_count"].long()
    valid = torch.arange(3, device=length.device)[None] < length[:, None]
    event = F.binary_cross_entropy_with_logits(
        out["round_logits"][valid], (y["form_grade"][valid] > 0).float()
    )
    counts = F.smooth_l1_loss(out["counts40"], y["global_counts"].float(), beta=0.25)
    rounds = F.cross_entropy(out["round_count_logits"], length - 1)
    return loss + 0.4 * event + 0.8 * counts + 0.1 * rounds


def refine(model, train, device):
    model.eval()
    model.zero_grad(set_to_none=True)
    truth = torch.as_tensor(train.y["stage_scores"], device=device, dtype=torch.float32)
    scores = torch.cat([
        model(**train.inputs(slice(i, i + 32), device))["stage"]
        for i in range(0, len(train), 32)
    ])
    scale = truth.std(0).clamp_min(0.01)
    sign = (truth[:, None] - truth[None]).sign()
    logits = (scores[:, None] - scores[None]) / (0.5 * scale)
    rank = (F.softplus(-sign * logits) * (sign != 0)).sum((0, 1))
    rank = rank / (sign != 0).sum((0, 1)).clamp_min(1)
    mse = ((scores - truth) / scale).square().mean(0)
    loss = (rank + mse).mean()
    loss.backward()
    params = [p for p in model.parameters() if p.grad is not None]
    norm = torch.stack([p.grad.square().sum() for p in params]).sum().sqrt()
    if not torch.isfinite(norm) or norm <= 0:
        raise FloatingPointError("Invalid gradient norm")
    with torch.no_grad():
        for p in params:
            p.add_(p.grad / norm, alpha=-0.0003)


def train(variant, checkpoint, data=DATA, device="cpu"):
    dataset = FineSkiing(data, "train", variant)
    model = HyperAQA(variant, dataset.codes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=150, eta_min=1e-6)
    for epoch in range(61):
        model.train()
        total = 0.0
        for indices in torch.randperm(len(dataset)).split(32):
            optimizer.zero_grad(set_to_none=True)
            out = model(**dataset.inputs(indices, device))
            loss = objective(out, dataset.targets(indices.numpy(), device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite objective")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        schedule.step()
        print(f"Epoch {epoch + 1:2d}  Loss {total / len(dataset):.5f}", flush=True)
    refine(model, dataset, device)
    path = Path(checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(variant=variant, model=model.state_dict()), path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=("V", "VL"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(**vars(parser.parse_args()))
