import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from fineskiing import DATA, STAGES, FineSkiing
from model import HyperAQA


def metrics(y, pred):
    truth = dict(zip(STAGES, y["stage_scores"].T), execution=y["execution_10"], final=y["score"])
    scores = dict(zip(STAGES, pred["stage"].T), execution=pred["execution"], final=pred["final_with_dd"])
    result = {}
    for name, target in truth.items():
        if not np.ptp(target) or not np.ptp(scores[name]):
            raise ValueError(f"Constant {name} scores")
        result[name.title() + "_SRCC"] = spearmanr(target, scores[name]).statistic
        error = (scores[name] - target) / np.ptp(target)
        result[name.title() + "_Rl2"] = 100 * np.mean(error ** 2)
    counts = pred["counts40"].astype(float)
    ap = []
    for positive, score in zip((y["global_counts"] > 0).T, counts.T):
        if positive.any():
            retrieved = score[None, :] >= score[positive, None]
            ap.append((retrieved[:, positive].sum(1) / retrieved.sum(1)).mean())
    result["mAP_pct"] = 100 * np.mean(ap)
    result["Count_MAE"] = np.abs(counts - y["global_counts"]).sum(1).mean()
    return result


@torch.inference_mode()
def evaluate(checkpoint, data=DATA, device="cpu", predictions=None):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    variant = state["variant"]
    test = FineSkiing(data, "test", variant)
    model = HyperAQA(variant, test.codes)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    parts = {"stage": [], "counts40": [], "occurrence": []}
    for i in range(0, len(test), 32):
        out = model(**test.inputs(slice(i, i + 32), device))
        for key in parts:
            parts[key].append(out[key].cpu().numpy())
    pred = {k: np.concatenate(v) for k, v in parts.items()}
    pred["execution"] = pred["stage"].astype(float).sum(1)
    pred["final_with_dd"] = 3 * pred["execution"] * test.dd
    if not all(np.isfinite(v).all() for v in pred.values()):
        raise FloatingPointError("Nonfinite prediction")
    if predictions is not None:
        Path(predictions).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(predictions, ids=test.ids, **pred)
    return metrics(test.y, pred)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    for name, value in evaluate(**vars(parser.parse_args())).items():
        print(f"{name:<18} {value:.2f}" if name == "mAP_pct" else f"{name:<18} {value:.4f}")
