"""Aggregate results.csv into a LaTeX table body for the supplement.

Reads  <root>/<phase>/results.csv  (columns test_bacc, test_sp, test_eo,
test_eod, ...) and prints / writes mean +- sample std rows per dataset, in a
form the supplement table can paste directly under `\\midrule`.

Usage:
    python make_table.py --phase confirm
    python make_table.py --phase confirm --out table_gr_baselines.tex
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASET_ORDER = ["pokec_z", "pokec_n", "income"]
MODEL_ORDER = ["FairGNN", "FairAC", "FairSIN", "GCN"]
MODEL_TEX = {
    "FairGNN": "FairGNN",
    "FairAC": "FairAC",
    "FairSIN": "FairSIN",
    "GCN": "plain GCN (no fairness term)",
}
MODEL_TEX_ZH = {
    "FairGNN": "FairGNN",
    "FairAC": "FairAC",
    "FairSIN": "FairSIN",
    "GCN": "纯GCN（无公平项）",
}


def mean_std(values):
    n = len(values)
    if n == 0:
        return None, None
    mu = sum(values) / n
    if n == 1:
        return mu, float("nan")
    sd = math.sqrt(sum((v - mu) ** 2 for v in values) / (n - 1))
    return mu, sd


def load(path: Path):
    groups = defaultdict(lambda: defaultdict(list))
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ds, method = row["dataset"], row["method"]
            for key in ("test_bacc", "test_sp", "test_eo", "test_eod"):
                if row.get(key) not in (None, ""):
                    groups[(ds, method)][key].append(float(row[key]))
    return groups


def fmt(mu, sd):
    if mu is None:
        return "--"
    return f"{100*mu:.2f} $\\pm$ {100*sd:.2f}"


def build(phase: str, name_map=None) -> str:
    name_map = name_map or MODEL_TEX
    groups = load(HERE / phase / "results.csv")
    lines = []
    for ds in DATASET_ORDER:
        present = [m for m in MODEL_ORDER if (ds, m) in groups]
        if not present:
            continue
        where = {"pokec_z": "Pokec-z", "pokec_n": "Pokec-n", "income": "Income"}[ds]
        n_seeds = max(len(v["test_bacc"]) for (d, m), v in groups.items() if d == ds)
        for method in present:
            g = groups[(ds, method)]
            lines.append(
                f"{where} & {name_map[method]} & {fmt(*mean_std(g['test_bacc']))} & "
                f"{fmt(*mean_std(g['test_sp']))} & {fmt(*mean_std(g['test_eo']))} & "
                f"{fmt(*mean_std(g['test_eod']))} \\\\"
            )
        lines.append("\\midrule")
    if lines and lines[-1] == "\\midrule":
        lines.pop()
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="confirm")
    ap.add_argument("--out", default=None)
    ap.add_argument("--template", default=str(HERE / "table_template.tex"), help="wrap the rows into this file")
    args = ap.parse_args()

    body = build(args.phase, MODEL_TEX_ZH if "zh" in Path(args.template).name else MODEL_TEX)
    if args.out:
        tpl = Path(args.template).read_text(encoding="utf-8")
        out = tpl.replace("%%ROWS%%", body)
        Path(args.out).write_text(out, encoding="utf-8")
        print(f"written {args.out}")
    else:
        print(body)


if __name__ == "__main__":
    main()
