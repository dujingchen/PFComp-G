# From-scratch fair-training baselines on the retained graph G_R

Motivation: the main comparison set covers FairGU and our own FGU-R, while the
full-graph fair-training baselines are argued about in prose and never given
numbers. This directory supplies those numbers on the same retained graph and
the same protocol.

## What this directory does

Trains full-graph fair-training methods **from scratch on $G_R$** (the physically
compressed retained graph), reusing the exact inputs of the main evaluation:

* splits, 1% random training-node deletion sets and retained graph come from
  `../fair_graph_baselines_20261027/benchmark_common.py:load_input`
  (the historical split/deletion assert still fires, so the contract is identical);
* only retained training labels / sensitive values are visible during training;
* evaluation on the frozen test nodes with the same metric code (`score()`),
  i.e. BAcc, ΔSP, ΔEOpp, ΔEOdds.

This is the "retrain from scratch" route already named in Sect. 3.1.3
(`sec:retrain-ref`), so it does **not** change the task setting.

## Framework status of the official code

| method  | official repository                     | framework      | used here |
|---------|-----------------------------------------|----------------|-----------|
| FairGNN | https://github.com/EnyanDai/FairGNN     | TensorFlow 1.x | PyTorch re-instantiation |
| FairAC  | https://github.com/donglgcn/FairAC      | PyTorch        | PyTorch re-instantiation |
| FairSIN | https://github.com/BUPT-GAMMA/FairSIN   | PyTorch        | PyTorch re-instantiation |

FairGNN's official code cannot run on the PyTorch 2.11 / CUDA 12.8 stack used
for this paper, so for a *single* training stack all three objectives are
re-instantiated in PyTorch (`baseline_models.py`). They are reported as a
reference for the retraining route, **never** as a reproduction of the original
numbers.

Implementation of the objectives (all on two-layer GCN, hidden 64, dropout 0.5):

* `GCN` – cross-entropy only (from-scratch sanity floor);
* `FairGNN` – CE + gradient-reversed sensitive-attribute adversary + covariance
  penalty |cov(ŝ, y)|;
* `FairAC` – CE + adversary + degree-normalised contribution reweighting + DP
  term (the official contribution estimator needs a second-order influence
  computation that is *not* re-derived → documented approximation);
* `FairSIN` – two-channel split (fair / sensitive) + adversary on the fair
  channel + orthogonality penalty.

Hyperparameters are fixed at the original papers' defaults and **not searched**
on our data: Adam, lr 5e-3, wd 1e-6, 1000 epochs, checkpoint selected on the
validation split by `BAcc − 0.5·ΔSP`.

## Run

Use the experiment interpreter (the one with torch); the sandbox python has no
torch.

```powershell
$py = "C:\Users\Administrator\AppData\Local\Programs\Python\Python310\python.exe"
cd D:\PFComp-G\research\baselines_fromscratch_20261213

# 1) smoke (1 seed, 60 epochs, CPU is enough)
& $py run_fromscratch.py --phase smoke

# 2) confirmation: 3 datasets x 5 paired seeds (23001-23005) x 4 methods
& $py run_fromscratch.py --phase confirm --seeds 23001 23002 23003 23004 23005 --epochs 1000
```

The npz inputs were archived; the runner auto-resolves
`research\carfgu_compensation_20261023` or
`local_archive\research\carfgu_compensation_20261023`, or pass `--data-dir`.

Runtime measured on CPU (RTX5070Ti GPU not available in this session):
≈35–45 s per cell, so 60 cells ≈ 40 min. On the GPU machine it is several times
faster.

## Outputs

```
confirm/results.csv                     # one row per (dataset, seed, method)
confirm/status.json                     # cached / complete / failed per cell
confirm/<dataset>/seed_<s>/<method>/    # complete.json (config+history), predictions.npz
```

## Fill the supplement table

```powershell
& $py make_table.py --phase confirm --template table_template_zh.tex `
    --out "D:\PFComp-G\中文版LaTeX\supplement_sections\s7_fromscratch_table.tex"
& $py make_table.py --phase confirm --template table_template.tex `
    --out "D:\PFComp-G\英文版LaTeX\supplement_sections\s7_fromscratch_table.tex"
```

Then the staged sections `supplement_sections/s7_fromscratch.tex` (Chinese and
English, already written) can be enabled by appending one line to
`supplement.tex`:

```latex
\input{supplement_sections/s7_fromscratch}
```

and recompiling the supplement twice.

## Caveats to keep in the paper

* These rows are **retraining**, not post-deletion compensation: do not rank
  them against PFComp-G in the same column, and do not claim SOTA over them.
* `FairAC` is an approximation of the official contribution estimator; say so
  in the caption or the section text.
* If the FGU authors later release code, replace the FGU-R row and re-check the
  wording in Sect. 3.1.3 / Supplement S1.5.
