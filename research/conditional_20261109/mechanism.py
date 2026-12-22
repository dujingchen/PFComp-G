"""Paired experiment separating base-rate differences from score-shift transfer."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
CORE_DIR = HERE.parent / "carfgu_compensation_20261023"
sys.path.insert(0, str(CORE_DIR))
import compensation_core as core


SEEDS = {"pilot": range(35101, 35109), "confirm": range(35201, 35233)}
SPLITS = ("train", "val", "audit", "test")
GROUP_SIZE = 1024
BASE_RATES = {"balanced": (0.5, 0.5), "base_rate_gap": (0.3, 0.7)}
INITIAL_WEIGHTS = (1.7, 0.16, 0.16)
PROXY_MEAN = 3.0
PROXY_NOISE_SD = 0.8
CLEAN_MEAN = 0.85
NEIGHBOR_WEIGHT = 0.15
WEIGHT = 0.5
KL = 0.1
PROX = 0.0001
LR = 0.001
STEPS = 200


class GraphScore(nn.Module):
    """Residual graph averaging followed by a trainable binary linear score."""

    def __init__(self, device):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(INITIAL_WEIGHTS, device=device))
        self.bias = nn.Parameter(torch.zeros((), device=device))

    def forward(self, x, edge):
        # Edges are sorted by target and each node has exactly four neighbors.
        source = edge[0].view(len(x), 4)
        neighbors = x[source].mean(dim=1)
        h = (1 - NEIGHBOR_WEIGHT) * x + NEIGHBOR_WEIGHT * neighbors
        score = self.bias + self.weight[0] * h[:, 0] + (
            self.weight[1] * h[:, 1] + self.weight[2] * h[:, 2]
        )
        return torch.stack((-0.5 * score, 0.5 * score), dim=1)


def generate(seed, rates, device):
    """Draw four graph components, one per split, with no edges between splits."""
    rng = np.random.default_rng(seed)
    groups, labels, features, edges, indices = [], [], [], [], {}
    block_size = 2 * GROUP_SIZE
    for split_number, split in enumerate(SPLITS):
        group = rng.permutation(np.repeat([0, 1], GROUP_SIZE))
        outcome = np.zeros(block_size, dtype=np.int64)
        for value, rate in enumerate(rates):
            shuffled = rng.permutation(np.flatnonzero(group == value))
            outcome[shuffled[:round(rate * GROUP_SIZE)]] = 1
        clean = CLEAN_MEAN * (2 * outcome - 1) + rng.normal(size=block_size)
        proxy = PROXY_MEAN * (2 * group - 1) + rng.normal(scale=PROXY_NOISE_SD, size=block_size)
        noise = rng.normal(scale=PROXY_NOISE_SD, size=block_size)
        groups.append(group)
        labels.append(outcome)
        features.append(np.column_stack((clean, proxy, noise)))
        start = split_number * block_size
        order = start + rng.permutation(block_size)
        rank = np.argsort(order)
        neighbor_rank = (rank[:, None] + np.array([-2, -1, 1, 2])) % block_size
        sources = order[neighbor_rank].ravel()
        targets = np.repeat(np.arange(start, start + block_size), 4)
        edges.append(np.stack([sources, targets]))
        indices[split] = torch.arange(start, start + block_size, device=device)
    y = torch.as_tensor(np.concatenate(labels), dtype=torch.long, device=device)
    s = torch.as_tensor(np.concatenate(groups), dtype=torch.long, device=device)
    x = torch.as_tensor(np.concatenate(features), dtype=torch.float32, device=device)
    edge = torch.as_tensor(np.concatenate(edges, axis=1), dtype=torch.long, device=device)
    swapped = x.clone()
    for split in ("audit", "test"):
        ids = indices[split]
        swapped[ids] = x[ids][:, [0, 2, 1]]
    return x, swapped, edge, y, s, indices


def signed_gaps(scores, labels, groups):
    mean = [scores[groups == group].mean() for group in (0, 1)]
    tpr = [scores[(groups == group) & (labels == 1)].mean() for group in (0, 1)]
    return torch.stack((mean[0] - mean[1], tpr[0] - tpr[1]))


@torch.no_grad()
def evaluate(model, x, edge, y, s, indices):
    model.eval()
    z = model(x, edge)
    prediction = z.argmax(dim=1).float()
    probability = z.softmax(dim=1)[:, 1]
    metrics = {}
    for split, ids in indices.items():
        pred, label, group = prediction[ids], y[ids], s[ids]
        hard = signed_gaps(pred, label, group).abs()
        soft = signed_gaps(probability[ids], label, group).abs().sum()
        tp = pred[label == 1].mean()
        tn = (1 - pred[label == 0]).mean()
        fpr = [pred[(label == 0) & (group == value)].mean() for value in (0, 1)]
        metrics[split] = {
            "bacc": float((tp + tn) / 2),
            "sp": float(hard[0]), "eo": float(hard[1]),
            "eod": float(torch.maximum(hard[1], (fpr[0] - fpr[1]).abs())),
            "soft": float(soft),
            "min_pos": min(int(((label == 1) & (group == value)).sum()) for value in (0, 1)),
            "constant_prediction": bool((pred == pred[0]).all()),
        }
    return metrics


def pre_compensation_features(model, x, edge, y, s, indices, val):
    model.eval()
    p = model(x, edge).softmax(dim=1)[:, 1]
    train_ids, val_ids = indices["train"], indices["val"]
    train_gap = signed_gaps(p[train_ids], y[train_ids], s[train_ids])
    val_gap = signed_gaps(p[val_ids], y[val_ids], s[val_ids])
    parameters = tuple(model.parameters())
    g_train = torch.autograd.grad(train_gap.abs().sum(), parameters, retain_graph=True)
    g_val = torch.autograd.grad(val_gap.abs().sum(), parameters)
    train_vector = torch.cat([v.flatten() for v in g_train])
    val_vector = torch.cat([v.flatten() for v in g_val])
    return {
        "val_gap": (val["sp"] + val["eo"]) / 2,
        "min_val_cell": val["min_pos"],
        "train_val_signed_alignment": float(((train_gap * val_gap) > 0).float().mean()),
        "grad_cosine": float(nn.functional.cosine_similarity(train_vector, val_vector, dim=0)),
        "near_threshold": float(((p[val_ids] - 0.5).abs() <= 0.05).float().mean()),
    }


def run_pair(seed, rates, device):
    x, swapped, edge, y, s, indices = generate(seed, rates, device)
    original = GraphScore(device)
    actions = {"aligned": {}, "proxy_swap": {}}
    for action in ("U", "StableCE", "C"):
        model = copy.deepcopy(original)
        if action != "U":
            core.fit(model, x, edge, y, s, indices["train"], WEIGHT if action == "C" else 0.0,
                     (STEPS,), KL, PROX, seed + 31571, lambda _: {}, lr=LR)
        actions["aligned"][action] = evaluate(model, x, edge, y, s, indices)
        actions["proxy_swap"][action] = evaluate(model, swapped, edge, y, s, indices)
        # Equal baseline proxy weights guarantee identical initial score decisions.
        if action == "U":
            with torch.no_grad():
                discrepancy = float((model(x, edge) - model(swapped, edge)).abs().max())
            paired = zip(actions["aligned"][action].values(), actions["proxy_swap"][action].values())
            same_hard = all(left[key] == right[key] for left, right in paired for key in ("bacc", "sp", "eo", "eod"))
            if discrepancy > 1e-5 or not same_hard:
                raise ValueError(f"Initial metrics differ between proxy variants for seed {seed}")
    features = pre_compensation_features(original, x, edge, y, s, indices, actions["aligned"]["U"]["val"])
    return features, actions


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=SEEDS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    output = args.output.resolve()
    manifest_path = output / "manifest.json"
    manifest = {
        "phase": args.phase, "seeds": list(SEEDS[args.phase]), "group_size_per_split": GROUP_SIZE,
        "base_rates_group0_group1": {key: list(value) for key, value in BASE_RATES.items()},
        "model": "Degree-4 graph residual averaging with trainable linear binary score, threshold 0.5",
        "design": "Both variants share the same training and validation inputs; two proxy channels exchange roles in audit/test only.",
        "initial_weights": list(INITIAL_WEIGHTS), "proxy_mean": PROXY_MEAN, "proxy_noise_sd": PROXY_NOISE_SD,
        "clean_mean": CLEAN_MEAN, "neighbor_weight": NEIGHBOR_WEIGHT,
        "steps": STEPS, "lr": LR, "fair_weight": WEIGHT, "kl": KL, "prox": PROX,
        "code_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in (Path(__file__), CORE_DIR / "compensation_core.py")},
        "torch": torch.__version__, "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Protocol, code, or phase changed; use a fresh output directory")
    else:
        write_json(manifest_path, manifest)
    for seed in SEEDS[args.phase]:
        for name, rates in BASE_RATES.items():
            paths = {variant: output / "episodes" / f"{name}_{variant}" / f"{seed}.json"
                     for variant in ("aligned", "proxy_swap")}
            if all(path.exists() for path in paths.values()):
                continue
            features, actions = run_pair(seed, rates, device)
            for variant, path in paths.items():
                write_json(path, {"dataset": f"{name}_{variant}", "seed": seed,
                                  "features": features, "actions": actions[variant]})
        print(f"DONE {args.phase} {seed}", flush=True)


if __name__ == "__main__":
    main()
