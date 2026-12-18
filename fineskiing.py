import re
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
DATA = next((p / "FineSkiing.npz" for p in (ROOT, ROOT.parent) if (p / "FineSkiing.npz").is_file()),
            Path("FineSkiing.npz"))
STAGES = ("air", "form", "landing")
ELEMENTS = ("T", "P", "L", "F", "dF", "tF")


def tokenize(action):
    code = action.removeprefix("b").removesuffix("s")
    parts = re.findall("dF|tF|[TPLF]", code)
    if not 1 <= len(parts) <= 3 or "".join(parts) != code:
        raise ValueError(f"Invalid action {action}")
    return [ELEMENTS.index(p) + 1 for p in parts] + [0] * (3 - len(parts))


class FineSkiing:
    def __init__(self, data, split, variant):
        if split not in ("train", "test") or variant not in ("V", "VL"):
            raise ValueError((split, variant))
        with np.load(data, allow_pickle=False) as arrays:
            def read(key):
                return arrays[f"{split}_{key}"]

            self.ids = read("ids").tolist()
            self.dd = read("dd")
            self.codes = torch.from_numpy(arrays["error_codes"])
            self.x = {
                "foreground": torch.from_numpy(read("foreground")),
                "global_features": torch.from_numpy(read("global_features")),
                "valid_mask": torch.from_numpy(read("valid_mask")),
                "dd": torch.tensor(self.dd, dtype=torch.float32),
            }
            self.y = {k: read(k) for k in ("stage_scores", "execution_10", "score")}

            if split == "train" or variant == "VL":
                index = read("action_index").astype(np.int64)
                tokens = np.array([tokenize(a) for a in arrays["actions"]], np.int64)[index]
            if variant == "VL":
                self.x["tokens"] = torch.from_numpy(tokens)
                self.x["action_features"] = torch.from_numpy(arrays["action_features"][index])

            if split == "train":
                form = read("form_grade").astype(np.int64)
                self.y["form_grade"] = form
                self.y["round_count"] = (tokens > 0).sum(1)
                counts = np.concatenate((
                    read("air_counts"), (form > 0).sum(1),
                    read("landing_counts"), read("timing_counts"),
                ), axis=1)
            else:
                counts = read("global_counts")
            self.y["global_counts"] = counts.astype(np.float32)

        if not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError("Empty split or duplicate IDs")
        if any(len(a) != len(self.ids) for a in (*self.x.values(), *self.y.values())):
            raise ValueError("Inconsistent split lengths")
        if not self.x["valid_mask"].any(-1).all() or not (self.dd > 0).all():
            raise ValueError("Missing stage features or invalid difficulty")

    def __len__(self):
        return len(self.ids)

    def inputs(self, indices, device):
        return {k: v[indices].to(device) for k, v in self.x.items()}

    def targets(self, indices, device):
        return {k: torch.as_tensor(v[indices], device=device) for k, v in self.y.items()}
