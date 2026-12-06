"""Calculations over saved Class-IL predictions and class-group membership."""

import numpy as np
from scipy.special import logsumexp

from hibacaml.data.common import TASK_CLASS_PAIRS
from hibacaml.reporting.integrity import require


def make_test_population(raw, labels):
    """One evaluator-owned ordering of the benchmark's canonical test rows."""
    return raw, labels, np.random.default_rng(0).permutation(len(labels))


def class_owners(class_groups, output_dim):
    labels = [label for group in class_groups for label in group]
    require(all(len(group) for group in class_groups) and sorted(labels) == list(range(output_dim)),
            "class groups must partition the global classes")
    owners = np.empty(output_dim, dtype=np.int32)
    for task_id, group in enumerate(class_groups):
        owners[list(group)] = task_id
    return owners


def groups_for_labels(owners, labels):
    require(labels.ndim == 1 and labels.dtype.kind in "iu" and np.all((labels >= 0) & (labels < len(owners))),
            "class ID outside the declared schedule")
    return owners[labels]


def cohort_row_ids(order, mask):
    ids = order[mask[order]]
    require(len(ids) > 0 and np.array_equal(np.sort(ids), np.flatnonzero(mask)),
            "empty, missing or duplicate held-out rows")
    return ids


def _newest_capture(arrays, previous_arrays, owners, boundary):
    """Join old test images by original row ID before counting previously correct answers."""
    old = np.flatnonzero(owners[arrays["label"]] < boundary)
    now = old[np.argsort(arrays["original_row"][old])]
    then = np.argsort(previous_arrays["original_row"])
    ids = arrays["original_row"][now]
    require(len(np.unique(ids)) == len(ids) and np.array_equal(ids, previous_arrays["original_row"][then])
            and np.array_equal(arrays["label"][now], previous_arrays["label"][then]),
            "old test rows or labels disagree across boundaries")
    labels = arrays["label"][now]
    was_correct = previous_arrays["prediction"][then] == labels
    predictions = arrays["prediction"][now]
    count = int(was_correct.sum())
    captured = int(np.count_nonzero(was_correct & (groups_for_labels(owners, predictions) == boundary)))
    newly_wrong = int(np.count_nonzero(was_correct & (predictions != labels)))
    return dict(previously_correct_old=count, newly_wrong_old=newly_wrong,
                old_to_newest=captured, old_to_newest_rate=captured / count if count else None)


def class_il_metrics(arrays, previous, *, owners=None, previous_arrays=None):
    """Score mixed outputs. Previous entries contain the earlier acquisition and peak accuracies."""
    labels, logits, pred = (arrays[name] for name in ("label", "logits", "prediction"))
    if owners is None:
        owners = class_owners(TASK_CLASS_PAIRS, logits.shape[1])
    true_groups = groups_for_labels(owners, labels)
    own = arrays["catalogue_owner"][arrays["choice"]] == true_groups
    correct = pred == labels
    loss = logsumexp(logits, axis=1) - logits[np.arange(len(labels)), labels]

    def group(mask):
        hits, misses = mask & own, mask & ~own
        return dict(examples=int(mask.sum()), correct=int(correct[mask].sum()), accuracy=float(correct[mask].mean()),
                    nll=float(loss[mask].mean()), own_support_rate=float(own[mask].mean()),
                    own_rows=int(hits.sum()), other_rows=int(misses.sum()),
                    accuracy_on_own=float(correct[hits].mean()) if hits.any() else None,
                    accuracy_on_other=float(correct[misses].mean()) if misses.any() else None)

    micro = group(np.ones(len(labels), bool))
    pairs = []
    for j in range(len(previous) + 1):
        mask = true_groups == j
        require(mask.any(), "missing test group", group=j)
        pair = group(mask)
        history = [r["pairs"][j] for r in previous[j:]] + [pair]
        pair.update(acquisition_accuracy=history[0]["accuracy"], acquisition_nll=history[0]["nll"],
                    accuracy_change_pp=100 * (pair["accuracy"] - history[0]["accuracy"]),
                    forgetting_pp=100 * (max(r["accuracy"] for r in history) - pair["accuracy"]),
                    nll_change=pair["nll"] - history[0]["nll"])
        pairs.append(pair)
    row = dict(boundary=len(previous), **micro, macro_accuracy=float(np.mean([p["accuracy"] for p in pairs])),
               macro_nll=float(np.mean([p["nll"] for p in pairs])), acquisition_accuracy=pairs[-1]["accuracy"],
               acquisition_nll=pairs[-1]["nll"])
    for field in ("forgetting_pp", "accuracy_change_pp", "nll_change"):
        row["mean_old_" + field] = float(np.mean([p[field] for p in pairs[:-1]])) if previous else None
    worst = max(range(len(previous)), key=lambda j: pairs[j]["forgetting_pp"], default=None)
    row.update(backward_transfer_pp=row["mean_old_accuracy_change_pp"], worst_old_group=worst,
               worst_old_forgetting_pp=pairs[worst]["forgetting_pp"] if worst is not None else None,
               previously_correct_old=None, newly_wrong_old=None, old_to_newest=None, old_to_newest_rate=None)
    if previous_arrays is not None:
        row.update(_newest_capture(arrays, previous_arrays, owners, len(previous)))
    return row, pairs
