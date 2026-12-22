"""Train fair graph methods *from scratch on the retained graph* G_R.

Every input (split, deletion set, retained graph, 1%-request protocol) comes
from ``research/fair_graph_baselines_20261027/benchmark_common.load_input``,
so these rows are directly comparable with the main 20-seed evaluation and use
the exact seeds (23001--23020) and deletion sets of Table 3/Table 4.

Usage (run in the experiment environment, GPU recommended):
    python run_fromscratch.py --phase smoke
    python run_fromscratch.py --phase confirm --methods FairGNN FairAC FairSIN
Outputs: results.csv, per-cell complete.json / predictions.npz under
         <out>/<phase>/<dataset>/seed_<s>/<method>/
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "fair_graph_baselines_20261027"
sys.path.insert(0, str(BASE))

import benchmark_common as bc  # noqa: E402
from benchmark_common import DATASETS, dump, load_input, score, seed_all, write_csv  # noqa: E402
from baseline_models import MethodConfig, Model, compute_loss, degrees, normalized_adj, predict_proba  # noqa: E402

METHODS = ["GCN", "FairGNN", "FairAC", "FairSIN"]

DATA_CANDIDATES = [
    Path(r"D:\PFComp-G\research\carfgu_compensation_20261023"),
    Path(r"D:\PFComp-G\local_archive\research\carfgu_compensation_20261023"),
]


def resolve_data_dir(explicit: str | None) -> Path:
    """The npz inputs moved from research/ into local_archive/ at some point."""
    if explicit:
        p = Path(explicit)
        assert (p / "pokec_z.npz").exists(), f"pokec_z.npz not found under {p}"
        return p
    for p in DATA_CANDIDATES:
        if (p / "pokec_z.npz").exists():
            return p
    raise FileNotFoundError("dataset npz not found; pass --data-dir")


def set_data_dir(path: Path) -> None:
    """benchmark_common resolves the npz location from its module-level OLD."""
    bc.OLD = path
    assert bc.OLD == path


def build_batch(dataset: str, seed: int, device: str):
    q, sp, deleted, keep, mapping, edge, redge = load_input(dataset, seed)
    y_full = q["y"].astype(np.int64)[keep]
    s_full = q["s"].astype(np.int64)[keep]
    x = torch.as_tensor(q["x"][keep], dtype=torch.float32, device=device)
    e = torch.as_tensor(redge, dtype=torch.long, device=device)
    adj = normalized_adj(e, len(keep), device)
    deg = degrees(e, len(keep))

    train_idx = torch.as_tensor(mapping[np.intersect1d(sp["train"], keep)], dtype=torch.long, device=device)
    split_idx = {k: mapping[v] for k, v in sp.items() if k != "train"}
    batch = dict(x=x, adj=adj, y=torch.as_tensor(y_full, device=device), s=torch.as_tensor(s_full, device=device), degree=deg)
    meta = dict(q=q, keep=keep, deleted=deleted, y_full=y_full, s_full=s_full, split_idx=split_idx)
    return batch, train_idx, meta


def train_one(cfg: MethodConfig, batch, train_idx, meta, device: str, log=print):
    seed_all(cfg.seed)
    model = Model(cfg, batch["x"].shape[1], split_channel=(cfg.name == "FairSIN")).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    y_full, s_full = meta["y_full"], meta["s_full"]
    val_idx = meta["split_idx"]["val"]

    best = dict(obj=-np.inf, epoch=-1, state=None, val=None)
    history = []
    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        opt.zero_grad()
        loss, parts = compute_loss(cfg, model, batch, train_idx)
        loss.backward()
        opt.step()
        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            prob = predict_proba(model, batch["x"], batch["adj"]).detach().cpu().numpy()
            m = score(prob, y_full, s_full, val_idx)
            obj = m["bacc"] - cfg.tradeoff * m["sp"]
            history.append(dict(epoch=epoch, loss=float(loss.item()), **{f"val_{k}": v for k, v in m.items()}, **{f"l_{k}": v for k, v in parts.items()}))
            if obj > best["obj"]:
                best = dict(obj=obj, epoch=epoch, state={k: v.detach().clone() for k, v in model.state_dict().items()}, val=m)
    wall = time.perf_counter() - t0

    model.load_state_dict(best["state"])
    prob = predict_proba(model, batch["x"], batch["adj"]).detach().cpu().numpy()
    test = score(prob, y_full, s_full, meta["split_idx"]["frozen_test"])
    audit = score(prob, y_full, s_full, meta["split_idx"]["audit"])
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return dict(best_epoch=best["epoch"], wall_seconds=wall, history=history,
                predictions=prob, test=test, audit=audit, val=best["val"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke", "confirm"], default="smoke")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--data-dir", default=None, help="directory holding pokec_z.npz / pokec_n.npz / income.npz")
    args = ap.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    set_data_dir(data_dir)
    print(f"data dir: {data_dir}")

    if args.phase == "smoke":
        seeds = args.seeds or [23001]
        epochs = args.epochs or 60
    else:
        seeds = args.seeds or list(range(23001, 23006))  # 5 paired seeds of the main evaluation
        epochs = args.epochs or 1000
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable, falling back to CPU (results are slow but valid)")
        args.device = "cpu"
    torch.set_num_threads(6)

    out = HERE / args.phase
    out.mkdir(parents=True, exist_ok=True)
    allrows, status = [], []
    for ds in args.datasets:
        for seed in seeds:
            try:
                batch, train_idx, meta = build_batch(ds, seed, args.device)
            except Exception as e:
                status.append(dict(dataset=ds, seed=seed, status="input_failed", error=repr(e)))
                continue
            for method in args.methods:
                folder = out / ds / f"seed_{seed}" / method
                folder.mkdir(parents=True, exist_ok=True)
                done = folder / "complete.json"
                cfg = MethodConfig(name=method, epochs=epochs, seed=seed)
                if done.exists():
                    allrows.extend(json.loads(done.read_text(encoding="utf-8"))["rows"])
                    status.append(dict(dataset=ds, seed=seed, method=method, status="cached"))
                    continue
                print(f"START {args.phase} {ds} seed={seed} {method} epochs={epochs}", flush=True)
                try:
                    res = train_one(cfg, batch, train_idx, meta, args.device)
                    row = dict(method=method, route="retrain_from_scratch_on_G_R", dataset=ds, seed=seed,
                               epochs=epochs, best_epoch=res["best_epoch"], wall_seconds=res["wall_seconds"],
                               **{f"test_{k}": v for k, v in res["test"].items()},
                               **{f"val_{k}": v for k, v in res["val"].items()})
                    np.savez_compressed(folder / "predictions.npz", prob=res["predictions"], retained_original_ids=meta["keep"],
                                        val_idx=meta["split_idx"]["val"], test_idx=meta["split_idx"]["frozen_test"])
                    dump(folder / "complete.json", dict(config=cfg.__dict__, rows=[row], history=res["history"]))
                    allrows.append(row)
                    status.append(dict(dataset=ds, seed=seed, method=method, status="complete"))
                    print(f"DONE {ds}/{seed}/{method} BAcc={res['test']['bacc']:.4f} SP={res['test']['sp']:.4f} "
                          f"EO={res['test']['eo']:.4f} ({res['wall_seconds']:.1f}s)", flush=True)
                except Exception as e:
                    dump(folder / "failure.json", dict(error=repr(e), traceback=traceback.format_exc()))
                    status.append(dict(dataset=ds, seed=seed, method=method, status="failed", error=repr(e)))
                    print(traceback.format_exc(), flush=True)
                write_csv(out / "results.csv", allrows)
                dump(out / "status.json", status)
            del batch, meta
            gc.collect()

    failed = [s for s in status if s["status"] == "failed"]
    print(f"FINISH {args.phase}: {len(allrows)} rows, {len(failed)} failed cells")
    if failed:
        raise RuntimeError(f"{len(failed)} failed cells are recorded in status.json")


if __name__ == "__main__":
    main()
