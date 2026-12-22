"""Independent, powered replication of the balanced-label mechanism contrast."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

import mechanism


SEEDS = range(35301, 35461)
VARIANTS = ("aligned", "proxy_swap")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    output = args.output.resolve()
    manifest_path = output / "manifest.json"
    rates = mechanism.BASE_RATES["balanced"]
    sources = (Path(__file__), Path(mechanism.__file__), mechanism.CORE_DIR / "compensation_core.py")
    manifest = {
        "phase": "balanced_powered_replication",
        "seeds": list(SEEDS),
        "base_rates_group0_group1": list(rates),
        "scenarios": [f"balanced_{variant}" for variant in VARIANTS],
        "run_pair": "Unmodified function from mechanism.py",
        "group_size_per_split": mechanism.GROUP_SIZE,
        "steps": mechanism.STEPS,
        "lr": mechanism.LR,
        "fair_weight": mechanism.WEIGHT,
        "kl": mechanism.KL,
        "prox": mechanism.PROX,
        "code_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Protocol, code, or device changed; use a fresh output directory")
    else:
        mechanism.write_json(manifest_path, manifest)

    for seed in SEEDS:
        paths = {variant: output / "episodes" / f"balanced_{variant}" / f"{seed}.json" for variant in VARIANTS}
        if all(path.exists() for path in paths.values()):
            continue
        features, actions = mechanism.run_pair(seed, rates, device)
        for variant, path in paths.items():
            mechanism.write_json(path, {"dataset": f"balanced_{variant}", "seed": seed,
                                        "features": features, "actions": actions[variant]})
        print(f"DONE balanced replication {seed}", flush=True)


if __name__ == "__main__":
    main()
