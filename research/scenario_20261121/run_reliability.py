"""Reuse the frozen compensation runner for the independent reliability cohort."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("scenario_compensation_runner", HERE / "run.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
import gap_reliability as reliability

PROTOCOL_PATH = HERE / "reliability_protocol.json"
study.PROTOCOL_PATH = PROTOCOL_PATH
study.PROTOCOL = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
original_evaluate = study.evaluate_episode


def evaluate_with_precheck(native, core, context, request_info):
    trace = io.StringIO()
    with contextlib.redirect_stdout(trace), contextlib.redirect_stderr(trace):
        unlearned = native.unlearn(context, "GNNDelete")
    (context["folder"] / "reliability_unlearning.log").write_text(trace.getvalue(), encoding="utf-8")
    model, fields, error = study.common.compact(native, unlearned, context)
    kept = np.setdiff1d(np.arange(len(context["y"])), context["deleted"])
    fields["indices"]["audit"] = torch.as_tensor(np.searchsorted(kept, context["sp"]["audit"]),
                                                   device=fields["x"].device)
    saved = dict(U=study.probabilities(model, fields), y=fields["y"].cpu().numpy(),
                 s=fields["s"].cpu().numpy(), original_ids=kept,
                 train=fields["indices"]["train"].cpu().numpy(),
                 audit=fields["indices"]["audit"].cpu().numpy())
    membership = reliability.member_features(saved, context["seed"], FROZEN["plan"])
    study.common.write_json(context["folder"] / "reliability_before_compensation.json", membership)
    del model, fields, unlearned
    return original_evaluate(native, core, context, request_info)


if __name__ == "__main__":
    parser_rule = sys.argv.index("--rule") + 1
    FROZEN = json.loads(Path(sys.argv[parser_rule]).read_text(encoding="utf-8"))
    if FROZEN.get("hypothesis_number") != 4 or FROZEN.get("condition_id") != "reliable_164":
        raise ValueError("Expected the frozen reliability hypothesis")
    study.evaluate_episode = evaluate_with_precheck
    study.main()
