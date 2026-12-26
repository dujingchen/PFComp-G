# PFComp-G

Post-unlearning fairness compensation for graph models.

The compensation module starts from an unlearned model and jointly optimizes classification and group fairness on retained training data, with fixed prediction and parameter references. Fairness improvements depend on the dataset and backend; this code does not certify unlearning.

## Contents
- `research/carfgu_compensation_20261023/compensation_core.py`: backend-independent compensation objective.
- `research/replication_20261024/experiments/`: compact retained-graph experiment and analysis entry points.
- `research/fair_graph_baselines_20261027/`: independent FGU reimplementation and benchmark drivers (not author-provided FGU code).

## Setup
Install a CUDA-compatible PyTorch and PyTorch Geometric build, then the remaining requirements. The experiments were run with an RTX 5070 Ti. Preserve this directory layout.

The backend adapter additionally requires separately obtained OpenGU at `CARFGU_20261022/OpenGU/GULib-master` and FairGU at `research/carfgu_redesign_20261023/sources/FairGU`. Obtain upstream software and data under their original terms:
- OpenGU: https://github.com/bwfan-bit/OpenGU
- FairGU: https://github.com/LuoRenqiang/FairGU

Place the permitted preprocessed `pokec_z.npz`, `pokec_n.npz`, `income.npz` inputs in `research/carfgu_compensation_20261023/`. Expected fields are x/y/s/row/col. Data, checkpoints and raw experiment outputs are not distributed here; the
per-seed summary JSON files under `research/` are included so that the reported
numbers can be traced.

## Run
From the repository root, run:
```
python research/replication_20261024/experiments/run_replication.py
python research/replication_20261024/experiments/analyze_replication.py
```
The experiment runner requires CUDA and the upstream dependencies above. It writes outputs locally; do not commit generated artifacts.

Archived checkpoints and per-seed model states are not distributed. Scripts that need them resolve the archive root from the `PFCOMP_ARCHIVE` environment variable (default: this repository), the backend modules from `PFCOMP_BACKEND_DIR`, and local outputs from `PFCOMP_LOCAL_ARCHIVE`. Frozen protocol configuration is supplied, but the repository is not a bundled data or binary environment package.

## Status
Research code release, MIT licensed (see LICENSE). Separately obtained upstream components retain their own licenses.
