"""Pre-compensation observations for one fixed retained-node split.

All rates and differences use the [0, 1] scale. Hard predictions use p > 0.5,
matching binary argmax with ties assigned to class zero.
Neither function selects a scenario threshold or reads another split implicitly.
Undefined rates, AUCs, and zero-denominator ratios are represented by None.
"""

import numpy as np
from sklearn.metrics import roc_auc_score


def _rate(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _difference(left, right):
    return float(left - right) if left is not None and right is not None else None


def _metrics(probability, labels):
    positive = labels == 1
    negative = labels == 0
    predicted_positive = probability > 0.5
    tp = int((positive & predicted_positive).sum())
    fp = int((negative & predicted_positive).sum())
    positive_count = int(positive.sum())
    negative_count = int(negative.sum())
    tpr = _rate(tp, positive_count)
    fpr = _rate(fp, negative_count)
    both_classes = positive_count > 0 and negative_count > 0
    return {
        "count": int(len(labels)),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "predicted_positive_count": int(predicted_positive.sum()),
        "tp": tp,
        "fp": fp,
        "fn": positive_count - tp,
        "tn": negative_count - fp,
        "positive_prediction_rate": _rate(int(predicted_positive.sum()), len(labels)),
        "tpr": tpr,
        "fpr": fpr,
        "fnr": _rate(positive_count - tp, positive_count),
        "auc": float(roc_auc_score(labels, probability)) if both_classes else None,
        "bacc": float((tpr + 1.0 - fpr) / 2.0) if both_classes else None,
    }


def _snapshot(probability, labels, groups):
    by_group = {
        str(group): _metrics(probability[groups == group], labels[groups == group])
        for group in (0, 1)
    }
    first, second = by_group["0"], by_group["1"]
    return {
        "overall": _metrics(probability, labels),
        "groups": by_group,
        "signed_sp": _difference(
            first["positive_prediction_rate"], second["positive_prediction_rate"]
        ),
        "signed_eopp": _difference(first["tpr"], second["tpr"]),
        "signed_fnr_difference": _difference(first["fnr"], second["fnr"]),
    }


def _group_transition(before, after, labels, bands):
    positive = labels == 1
    negative = labels == 0
    before_fn = positive & (before <= 0.5)
    after_fn = positive & (after <= 0.5)
    new_fn = after_fn & (before > 0.5)
    new_count = int(new_fn.sum())
    all_fn_count = int(after_fn.sum())
    near_new_fn = {}
    near_all_fn = {}
    near_negative = {}
    for band in bands:
        key = format(band, ".12g")
        below_boundary = (after >= 0.5 - band) & (after <= 0.5)
        negative_at_boundary = negative & (after >= 0.5 - band) & (after <= 0.5 + band)
        new_near_count = int((new_fn & below_boundary).sum())
        all_near_count = int((after_fn & below_boundary).sum())
        near_new_fn[key] = {
            "count": new_near_count,
            "ratio": _rate(new_near_count, new_count),
        }
        near_all_fn[key] = {
            "count": all_near_count,
            "ratio": _rate(all_near_count, all_fn_count),
        }
        near_negative[key] = {
            "count": int(negative_at_boundary.sum()),
            "at_or_below_threshold_count": int((negative_at_boundary & (after <= 0.5)).sum()),
            "above_threshold_count": int(
                (negative_at_boundary & (after > 0.5)).sum()
            ),
        }
    positive_count = int(positive.sum())
    return {
        "positive_count": positive_count,
        "negative_count": int(negative.sum()),
        "before_fn_count": int(before_fn.sum()),
        "all_fn_count": all_fn_count,
        "new_fn_count": new_count,
        "recovered_fn_count": int((before_fn & (after > 0.5)).sum()),
        "fnr_change": _rate(all_fn_count - int(before_fn.sum()), positive_count),
        "near_new_fn": near_new_fn,
        "near_all_fn": near_all_fn,
        "near_negative": near_negative,
    }


def describe_transition(
    before_probability,
    after_probability,
    labels,
    groups,
    indices,
    bands=(0.025, 0.05, 0.1),
):
    """Describe changes on one TRAIN or AUDIT set of retained nodes.

    Inputs are one-dimensional arrays for all retained nodes. ``indices`` selects
    the split using compact retained-node indices. Before/after predictions must
    refer to the same nodes in the same order. The caller determines whether the
    before snapshot uses the original graph or retained graph and records that
    provenance in its own experiment output.
    """
    arrays = [
        np.asarray(before_probability, dtype=float),
        np.asarray(after_probability, dtype=float),
        np.asarray(labels),
        np.asarray(groups),
    ]
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("Probabilities, labels, and groups must be one-dimensional")
    if len({len(array) for array in arrays}) != 1:
        raise ValueError("Probabilities, labels, and groups must have matching lengths")
    for probability in arrays[:2]:
        if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
            raise ValueError("Probabilities must be finite and between zero and one")
    if not np.isin(arrays[2], [0, 1]).all() or not np.isin(arrays[3], [0, 1]).all():
        raise ValueError("Labels and groups must be binary zero/one arrays")
    selected = np.asarray(indices)
    if selected.ndim != 1:
        raise ValueError("Split indices must be one-dimensional")
    if selected.size and not np.issubdtype(selected.dtype, np.integer):
        raise ValueError("Split indices must be integers")
    selected = selected.astype(np.int64)
    if selected.size and ((selected < 0).any() or (selected >= len(arrays[0])).any()):
        raise ValueError("Split indices are outside the retained-node arrays")
    if len(np.unique(selected)) != len(selected):
        raise ValueError("Split indices must identify distinct nodes")
    bands = tuple(float(band) for band in bands)
    if any(not np.isfinite(band) or not 0 < band <= 0.5 for band in bands):
        raise ValueError("Boundary bands must be finite and in (0, 0.5]")
    if len(set(bands)) != len(bands):
        raise ValueError("Boundary bands must be distinct")

    before_probability, after_probability, labels, groups = (
        array[selected] for array in arrays
    )
    before = _snapshot(before_probability, labels, groups)
    after = _snapshot(after_probability, labels, groups)
    cells = {
        str(group): {
            str(label): int(((groups == group) & (labels == label)).sum())
            for label in (0, 1)
        }
        for group in (0, 1)
    }
    transitions = {
        str(group): _group_transition(
            before_probability[groups == group],
            after_probability[groups == group],
            labels[groups == group],
            bands,
        )
        for group in (0, 1)
    }
    return {
        "count": int(len(selected)),
        "cells": cells,
        "min_cell": min(count for group in cells.values() for count in group.values()),
        "threshold": 0.5,
        "positive_if_equal": False,
        "bands": list(bands),
        "before": before,
        "after": after,
        "transition": {
            "groups": transitions,
            "fnr_change_difference": _difference(
                after["signed_fnr_difference"], before["signed_fnr_difference"]
            ),
        },
    }


def candidate_features(train_summary, audit_summary):
    """Return pre-compensation observations without assigning scenario membership.

    ``audit_harmed_group`` identifies the group with the greater *relative* FNR
    change in AUDIT. This can exist even when both groups improved; the selected
    group's absolute change and an increase indicator are therefore also returned.
    AUC losses are maxima over groups in TRAIN and AUDIT. BAcc loss uses the two
    overall split metrics, with a separate group BAcc loss. Losses are clipped at
    zero. Missing any required group metric gives None for the corresponding
    combined feature, preserving incomplete support instead of ignoring it.
    """
    summaries = {"train": train_summary, "audit": audit_summary}
    fnr_differences = {
        split: summary["transition"]["fnr_change_difference"]
        for split, summary in summaries.items()
    }
    train_difference, audit_difference = fnr_differences["train"], fnr_differences["audit"]
    harmed_group = None
    if audit_difference is not None and not np.isclose(audit_difference, 0.0, rtol=0, atol=1e-12):
        harmed_group = "0" if audit_difference > 0 else "1"
    same_direction = None
    if train_difference is not None and audit_difference is not None:
        train_is_zero = np.isclose(train_difference, 0.0, rtol=0, atol=1e-12)
        audit_is_zero = np.isclose(audit_difference, 0.0, rtol=0, atol=1e-12)
        if not train_is_zero and not audit_is_zero:
            same_direction = bool(np.sign(train_difference) == np.sign(audit_difference))

    group_auc_after = []
    group_auc_losses = []
    overall_bacc_losses = []
    group_bacc_losses = []
    new_fn_counts = {}
    group_fnr_changes = {}
    for split, summary in summaries.items():
        overall_bacc_losses.append(_difference(
            summary["before"]["overall"]["bacc"],
            summary["after"]["overall"]["bacc"],
        ))
        new_fn_counts[split] = {}
        group_fnr_changes[split] = {}
        for group in ("0", "1"):
            before = summary["before"]["groups"][group]
            after = summary["after"]["groups"][group]
            group_auc_after.append(after["auc"])
            group_auc_losses.append(_difference(before["auc"], after["auc"]))
            group_bacc_losses.append(_difference(before["bacc"], after["bacc"]))
            transition = summary["transition"]["groups"][group]
            new_fn_counts[split][group] = transition["new_fn_count"]
            group_fnr_changes[split][group] = transition["fnr_change"]

    def complete_minimum(values):
        return float(min(values)) if all(value is not None for value in values) else None

    def complete_maximum_loss(values):
        return float(max(0.0, *values)) if all(value is not None for value in values) else None

    audit_after = audit_summary["after"]
    signed_sp, signed_eopp = audit_after["signed_sp"], audit_after["signed_eopp"]
    audit_headroom = None
    if signed_sp is not None and signed_eopp is not None:
        audit_headroom = float((abs(signed_sp) + abs(signed_eopp)) / 2.0)
    harmed_near_new_fn = None
    harmed_new_fn_counts = None
    harmed_fnr_change = None
    harmed_absolute_increase = None
    if harmed_group is not None:
        harmed_near_new_fn = {
            split: summary["transition"]["groups"][harmed_group]["near_new_fn"]
            for split, summary in summaries.items()
        }
        harmed_new_fn_counts = {
            split: new_fn_counts[split][harmed_group] for split in summaries
        }
        harmed_fnr_change = group_fnr_changes["audit"][harmed_group]
        harmed_absolute_increase = harmed_fnr_change > 0
    return {
        "min_cell": min(train_summary["min_cell"], audit_summary["min_cell"]),
        "all_cells_nonempty": min(train_summary["min_cell"], audit_summary["min_cell"]) > 0,
        "audit_harmed_group": harmed_group,
        "audit_harmed_group_fnr_change": harmed_fnr_change,
        "audit_has_absolute_fnr_increase": harmed_absolute_increase,
        "train_audit_direction_agree": same_direction,
        "fnr_change_difference": fnr_differences,
        "group_fnr_changes": group_fnr_changes,
        "new_fn_counts": new_fn_counts,
        "harmed_group_new_fn_counts": harmed_new_fn_counts,
        "harmed_group_near_new_fn": harmed_near_new_fn,
        "min_group_auc": complete_minimum(group_auc_after),
        "max_auc_loss": complete_maximum_loss(group_auc_losses),
        "max_bacc_loss": complete_maximum_loss(overall_bacc_losses),
        "max_group_bacc_loss": complete_maximum_loss(group_bacc_losses),
        "audit_headroom": audit_headroom,
    }


def _selfcheck():
    import json

    labels = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    before = np.array([0.8, 0.6, 0.2, 0.3, 0.8, 0.4, 0.2, 0.3])
    after = np.array([0.49, 0.2, 0.48, 0.7, 0.9, 0.45, 0.4, 0.55])
    summary = describe_transition(before, after, labels, groups, np.arange(8))
    first = summary["transition"]["groups"]["0"]
    second = summary["transition"]["groups"]["1"]
    assert first["new_fn_count"] == 2
    assert first["near_new_fn"]["0.025"] == {"count": 1, "ratio": 0.5}
    assert second["new_fn_count"] == 0
    assert second["near_new_fn"]["0.1"] == {"count": 0, "ratio": None}
    assert second["near_all_fn"]["0.1"] == {"count": 1, "ratio": 1.0}
    assert first["near_negative"]["0.025"]["count"] == 1
    assert summary["before"]["signed_sp"] == 0.25
    assert summary["after"]["signed_sp"] == -0.25
    assert summary["transition"]["fnr_change_difference"] == 1.0
    assert summary["after"]["overall"]["auc"] == 7 / 16
    assert summary["after"]["overall"]["bacc"] == 0.375
    features = candidate_features(summary, summary)
    assert features["audit_harmed_group"] == "0"
    assert features["train_audit_direction_agree"] is True
    assert features["min_group_auc"] == 0.25
    assert features["max_auc_loss"] == 0.75
    assert features["max_bacc_loss"] == 0.5
    assert features["max_group_bacc_loss"] == 0.75
    assert features["audit_headroom"] == 0.375

    # Ties are negative, matching native binary argmax. A node falling to 0.5
    # is newly missed; a previously tied positive that rises above it recovers.
    ties = describe_transition(
        np.array([0.51, 0.5, 0.5, 0.2]),
        np.array([0.5, 0.51, 0.49, 0.2]),
        np.array([1, 1, 0, 0]),
        np.array([0, 0, 0, 0]),
        np.array([0, 1, 2, 3]),
    )
    assert ties["transition"]["groups"]["0"]["new_fn_count"] == 1
    assert ties["transition"]["groups"]["0"]["recovered_fn_count"] == 1
    assert ties["min_cell"] == 0
    incomplete = candidate_features(ties, ties)
    assert incomplete["min_group_auc"] is None
    assert incomplete["audit_harmed_group"] is None
    assert incomplete["harmed_group_near_new_fn"] is None

    # Only the requested split contributes, even with reordered compact indices.
    subset = describe_transition(before, after, labels, groups, np.array([7, 4]))
    assert subset["count"] == 2
    assert subset["after"]["groups"]["0"]["count"] == 0
    assert subset["after"]["groups"]["1"]["auc"] == 1.0
    empty = describe_transition(before, after, labels, groups, np.array([], dtype=int))
    assert empty["after"]["overall"]["auc"] is None
    assert empty["min_cell"] == 0
    json.dumps([summary, features, ties, incomplete, subset, empty], allow_nan=False)
    for bad_indices in (np.array([0, 0]), np.array([-1]), np.array([8]), np.array([0.5])):
        try:
            describe_transition(before, after, labels, groups, bad_indices)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid split indices were accepted")
    print("diagnostics selfcheck passed")


if __name__ == "__main__":
    _selfcheck()
