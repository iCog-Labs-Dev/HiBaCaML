"""Split-MNIST experiment runner for HiBaCaML."""

from __future__ import annotations
import argparse
import ast
import csv
import gc
import hashlib
import json
import pickle
import sys
from dataclasses import fields, is_dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import jax
import jax.numpy as jnp
import numpy as np
from fabricpc.graph_initialization.state_initializer import FeedforwardStateInit
from scipy.special import logsumexp

sys.path.append(".")

from hibacaml.reporting.logger import log_progress
from hibacaml import (
    build_split_mnist_tasks,
    build_trainer,
    export_run_artifacts,
    make_hibacaml_config,
    override,
    prepare_run_root,
)
from hibacaml.config import HiBaCaMLConfig
from hibacaml.control.replay_bank import SelectorBank
from hibacaml.graph import create_hibacaml_structure
from hibacaml.training import HiBaCaMLBackpropTrainer, HiBaCaMLPCTrainer
from hibacaml.training.pc import HiBaCaMLPCInference
from hibacaml.control.shells import SLOT_SWAP, ROLE_RELABEL
from hibacaml.training.trainer import adam_count
from hibacaml.experiment import log_runtime, require_production_runtime
from hibacaml.control.router import Router, canonical_support
from hibacaml.data.mnist import (
    DESKEWED_EXTENDED_TANGENT, SHIFT_ROTATION_TANGENT, ROUTER_HISTORIES, _normalize_images, router_profile,
)
from hibacaml.reporting.integrity import fingerprint, learning_state_signature, preserve_reporting_state, require
from hibacaml.training.shared import build_single_support_clamps
from hibacaml.reporting import (
    best_swap_gains,
    build_run_snapshot,
    export_task_artifacts,
    mean_forgetting,
    mean_seen_accuracy,
    phi_trajectory,
    plot_sequential_run,
    save_checkpoint,
    support_entropy_trajectory,
    support_sequence,
    task_metric_rows,
    task_summary_row,
    write_run_records,
)


MODE = "default"
LEARNING = "backprop"                  # "pc" or "backprop"
PROTOCOL = "class_il"                      # or "task_il"
PROTOTYPES_PER_SUPPORT = 20
SHELL_EDIT_MODE = SLOT_SWAP                # or ROLE_RELABEL
ROUTER_MODE = DESKEWED_EXTENDED_TANGENT  # use SHIFT_ROTATION_TANGENT for the fast control, or None for Task-IL
TASKS_LIMIT = None                     # e.g. 2, 5, or None for all
VALIDATION_FRACTION = 0.10             # per task, carved from its training data; audits read it

# Any HiBaCaMLConfig field to override for this run.
OVERRIDES = {
    "batch_size": 1024,
    "patch_size": (28, 28),            # flattened (28, 28), or sixteen patches (7, 7)
    "exact_search__static_support_batch_size": 32,
    "exact_search__neighbor_support_batch_size": 32,
    "exact_search__boundary_current_data_batch_size": 128,
    "exact_search__rollout_train_data_batch_size": 128,
    "exact_search__boundary_worst_old_data_batch_size": 128,
    "exact_search__boundary_mixed_old_data_batch_size": 128,
    "exact_search__local_swap_audit_data_batch_size": 128,
    "exact_search__demotion_audit_data_batch_size": 128,
}


def _file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _saved_supports(state, pool, boundary):
    snapshots = state.task_support_snapshots
    require(set(snapshots) == set(range(boundary + 1)), "incomplete support history")
    prefix = tuple(snapshots[t].nonshared for t in range(boundary + 1))
    for support in prefix:
        require(len(support) == pool.topk_nonshared and tuple(sorted(set(support))) == support
                and all(pool.shared_count <= c < pool.total_columns for c in support), "invalid nonshared support")
    return prefix


def _saved_config(values, template):
    require(set(values) == {f.name for f in fields(template)}, "incompatible saved configuration")
    args = {}
    for name, value in values.items():
        default = getattr(template, name)
        if is_dataclass(default):
            value = _saved_config(value, default)
        elif isinstance(default, tuple):
            value = tuple(value)
        args[name] = value
    return replace(template, **args)


def load_routed_model(run_root, boundary):
    """Load a trusted Class-IL boundary for frozen prediction, without training data or a selector bank read."""
    root = Path(run_root)
    summary = json.loads((root / "run_summary.json").read_text())
    require(0 <= boundary < len(summary["boundaries"]), "invalid boundary")
    record = summary["boundaries"][boundary]
    meta = summary["protocol"]
    cfg = _saved_config(summary["config"], HiBaCaMLConfig())
    require(cfg.output_dim == 10 and meta["composer_query"] == "zero" and meta["model_seed"] == cfg.seed
            and record["boundary"] == boundary, "incompatible Class-IL boundary")
    model_path = root / record["checkpoint"]["path"]
    bank_path = root / record["bank"]["path"]
    digest = _file_sha256(model_path)
    require(digest == record["checkpoint"]["sha256"] and _file_sha256(bank_path) == record["bank"]["sha256"],
            "checkpoint or router bank hash mismatch")
    with model_path.open("rb") as stream:
        payload = pickle.load(stream)
    require(payload["experiment_metadata"] == meta and meta["readout"] == "global_ten_way",
            "checkpoint protocol differs from summary")
    state = payload["persistent_state"]
    prefix = tuple(tuple(r["nonshared"]) for r in summary["boundaries"][:boundary + 1])
    require(payload["task_id"] == boundary and state.global_step == record["global_step"]
            and _saved_supports(state, cfg.column_pool, boundary) == prefix,
            "checkpoint support or step mismatch")
    profile = router_profile(meta["router_mode"], cfg.patch_size, seed=cfg.seed,
                             centroids_per_support=meta.get("prototypes_per_support", 20))
    bank = Router.load(bank_path, profile=profile, history=summary["run_id"], supports=prefix, checkpoint_sha256=digest)
    graph = create_hibacaml_structure(cfg, HiBaCaMLPCInference(eta_infer=cfg.eta_infer, infer_steps=cfg.infer_steps),
                                      graph_state_initializer=FeedforwardStateInit(), shared_k_connectivity="dense")
    trainer_cls = {"backprop": HiBaCaMLBackpropTrainer, "pc": HiBaCaMLPCTrainer}[meta.get("learning", "backprop")]
    trainer = trainer_cls(cfg, graph, payload["params"], opt_state=payload["opt_state"],
                          persistent_state=state, emit_run_artifacts=False, selector_bank=SelectorBank(root),
                          experiment_metadata=meta, run_id=summary["run_id"])
    return trainer, bank


def load_reference_router(study_root, *, mode, patch_size, history, supports):
    """Restore a frozen MNIST prefix from its original count/refinement study."""
    profile = router_profile(mode, patch_size)
    root = Path(study_root)
    model, _ = ROUTER_HISTORIES[tuple(patch_size)]
    summary = json.loads((root / "run_summary.json").read_text())
    if (summary["status"] != "complete" or summary["split"] != "validation"
            or Path(summary["histories"][model]["source"]).name != history):
        raise ValueError("reference study and requested history disagree")
    # These keys belong to the original study archives.
    if profile.identity["mode"] == SHIFT_ROTATION_TANGENT:
        folder, key = "centroids", "k20"
    else:
        folder, key = "router_state", "D_centroids_k20"
    with (root / "fit.csv").open(newline="") as stream:
        rows = {int(r["task"]): r for r in csv.DictReader(stream)
                if r["model"] == model and int(r["count"]) == profile.centroids_per_support}
    entries = []
    for boundary, expected in enumerate(supports):
        row = rows[boundary]
        with np.load(root / model / folder / f"entry_{boundary}.npz", allow_pickle=False) as entry:
            support, centers = canonical_support(entry["support"]), entry[key]
        if support != canonical_support(expected) or support != canonical_support(ast.literal_eval(row["support"])):
            raise ValueError(f"reference support mismatch at boundary {boundary}")
        record = dict(support=support, seed=profile.fit_seed(boundary), examples=int(row["examples"]),
                      iterations=int(row["iterations"]), inertia=float(row["inertia"]),
                      fit_rows_sha256=row["fit_rows_sha256"], centroid_sha256=row["centroid_sha256"])
        entries.append((centers, record))
    return Router.from_entries(profile, history, entries)


def _predict_support(trainer, images, support, key):
    """Predict from original normalized pixels and saved certificates with a zero query."""
    cfg = trainer.cfg
    mask = trainer.build_support_mask(support)
    certs = trainer.certificate_controller.certificate_matrix(trainer.persistent_state, mask)
    zero_query = jnp.zeros(cfg.composer.query_dim, dtype=jnp.float32)
    # One compiled batch shape even when only one image routes to this support.
    zeros = jnp.zeros((cfg.batch_size, cfg.output_dim), dtype=jnp.float32)
    targets = {"y": zeros, "hier_global": zeros,
               "hier_mid": jnp.zeros((cfg.batch_size, cfg.hierarchy.mid_targets, cfg.output_dim), dtype=jnp.float32)}
    parts = []
    for start in range(0, len(images), cfg.batch_size):
        batch = images[start:start + cfg.batch_size]
        size = len(batch)
        if size < cfg.batch_size:
            batch = np.pad(batch, ((0, cfg.batch_size - size), (0, 0), (0, 0), (0, 0)), mode="edge")
        clamps = build_single_support_clamps(trainer.structure, {"x": batch}, zero_query, mask,
                                             certs, include_targets=False)
        probabilities = trainer._evaluate_prepared_batch(trainer.params, clamps, targets, key)[0]
        parts.append(np.asarray(probabilities)[:size])
    result = np.concatenate(parts)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite routed prediction")
    return result


def _group_predictions(trainer, images, decision, key, *, known_support=None, known_probs=None):
    probabilities = np.empty((len(images), trainer.cfg.output_dim), dtype=np.float32)
    for index, support in enumerate(decision.catalogue):
        positions = np.flatnonzero(decision.choices == index)
        if len(positions):
            probabilities[positions] = (known_probs[positions] if support == known_support else
                                        _predict_support(trainer, images[positions], support, key))
    return probabilities


def _class_il_output(trainer, bank, raw, key, work=None):
    """Image-only inference. Scatter the graph output and pre-softmax branch sum into input order."""
    cfg, graph = trainer.cfg, trainer.structure
    snapshots = trainer.persistent_state.task_support_snapshots
    require(bank.history == trainer.run_id and bank.supports == tuple(snapshots[t].nonshared for t in sorted(snapshots))
            and bank.profile.identity["patch_size"] == list(cfg.patch_size), "router and model history disagree")
    meta = trainer.experiment_metadata
    require(bank.profile.identity["mode"] == meta["router_mode"]
            and bank.profile.centroids_per_support == meta.get("prototypes_per_support", 20)
            and bank.profile.seed_prefix[0] == cfg.seed, "router profile differs from checkpoint")
    decision = bank.route(raw)
    probs = np.empty((len(raw), cfg.output_dim), np.float32)
    logits = np.empty(probs.shape, np.float64)
    meta = graph.config["hibacaml"]
    zero = jnp.zeros(cfg.composer.query_dim, jnp.float32)
    pc = isinstance(trainer, HiBaCaMLPCTrainer)
    readout = trainer._programs["routed_readout"] if pc else trainer._run_evaluation_inference
    for index, support in enumerate(decision.catalogue):
        rows = np.flatnonzero(decision.choices == index)
        if not len(rows):
            continue
        mask = trainer.build_support_mask(support)
        certs = trainer.certificate_controller.certificate_matrix(trainer.persistent_state, mask)
        group_key = jax.random.fold_in(key, index)
        for chunk, start in enumerate(range(0, len(rows), cfg.batch_size)):
            ids = rows[start:start + cfg.batch_size]
            x = _normalize_images(raw[ids])
            x = np.pad(x, ((0, cfg.batch_size - len(ids)), (0, 0), (0, 0), (0, 0)), mode="edge")
            clamps = build_single_support_clamps(graph, {"x": x}, zero, mask, certs, include_targets=False)
            output = readout(trainer.params, clamps, jax.random.fold_in(group_key, chunk))
            if work is not None:
                work["test_batches"] += 1
                work["test_observations"] += len(ids)
                work["padding_rows"] += cfg.batch_size - len(ids)
            if pc:
                probs[ids], logits[ids] = (np.asarray(value)[:len(ids)] for value in output)
                continue
            pooled, correction, probability = (np.asarray(output.nodes[name].z_mu)[:len(ids)] for name in
                (meta["pooled_logits_node"], meta["composer_node"], graph.task_map["y"]))
            require(pooled.shape == correction.shape == probability.shape == (len(ids), cfg.output_dim),
                    "unexpected classifier output shape")
            logits[ids] = pooled.astype(np.float64) + (cfg.composer.scale * correction).astype(np.float32)
            probs[ids] = probability
    require(np.isfinite(probs).all() and np.isfinite(logits).all(), "nonfinite routed output")
    return probs, logits, decision


def predict_routed(trainer, router, raw_images, key):
    """Image-only prediction. Return probabilities in input order and the routing decision."""
    if trainer.cfg.output_dim == 10:
        probs, _, decision = _class_il_output(trainer, router, raw_images, key)
        return probs, decision
    snapshots = trainer.persistent_state.task_support_snapshots
    identity = router.profile.identity
    mode = identity.get("mode")
    if (tuple(snapshots[t].nonshared for t in sorted(snapshots)) != router.supports
            or mode not in (DESKEWED_EXTENDED_TANGENT, SHIFT_ROTATION_TANGENT)
            or identity != router_profile(mode, trainer.cfg.patch_size).identity
            or (trainer.run_id and trainer.run_id != router.history)):
        raise ValueError("router bank does not match this model and its saved supports")
    decision = router.route(raw_images)
    images = _normalize_images(np.asarray(raw_images))
    return _group_predictions(trainer, images, decision, key), decision


def _macro(rows):
    return {name: float(np.mean([row[name] for row in rows]))
            for name in ("accuracy", "ce", "own_support_rate", "oracle_accuracy", "oracle_ce", "oracle_gap")}


def _routing_validation(trainer, router, tasks):
    """Matched zero-query measurements. Only the evaluator knows the supplied support."""
    reports = {}
    key = jax.random.PRNGKey(0)
    for task in tasks:
        loader = task.validation_loader
        n = loader.examples
        if not n:
            raise ValueError(f"no validation examples for task {task.task_id}")
        supplied = trainer.persistent_state.task_support_snapshots[task.task_id].nonshared
        choices, routed, oracle = [], [], []
        for start in range(0, n, loader.batch_size):
            raw = loader.images[start:min(start + loader.batch_size, n)]
            decision = router.route(raw)
            images = _normalize_images(raw)
            batch_key = jax.random.fold_in(key, start // loader.batch_size)
            own = _predict_support(trainer, images, supplied, batch_key)
            chosen = _group_predictions(trainer, images, decision, batch_key,
                                        known_support=supplied, known_probs=own)
            choices.append(decision.choices)
            routed.append(chosen)
            oracle.append(own)

        labels = loader.targets[:n].argmax(axis=1)
        indices = np.concatenate(choices).astype(np.int32)
        record = {"examples": n, "choices_sha256": fingerprint(indices),
                  "own_support_rate": float(np.mean(indices == decision.catalogue.index(supplied)))}
        for prefix, parts in (("", routed), ("oracle_", oracle)):
            probs = np.concatenate(parts)
            record[prefix + "accuracy"] = float(np.mean(probs.argmax(axis=1) == labels))
            true_probs = probs[np.arange(n), labels].astype(np.float64)
            record[prefix + "ce"] = float(-np.log(np.clip(true_probs, 1e-7, 1.)).mean())
        record["oracle_gap"] = record["oracle_accuracy"] - record["accuracy"]
        reports[task.task_id] = record
    return {"tasks": reports, "macro": _macro(reports.values()),
            "examples": sum(row["examples"] for row in reports.values())}


def _observe_routing(trainer, router, seen, row_digests, checkpoint, run_root):
    task = seen[-1]
    boundary = task.task_id
    snapshots = trainer.persistent_state.task_support_snapshots
    support = snapshots[boundary].nonshared
    if router.supports != tuple(snapshots[i].nonshared for i in range(boundary)):
        raise ValueError("previous saved supports changed after router acquisition")
    pool = trainer.cfg.column_pool
    eligible = range(pool.shared_count, pool.total_columns)
    if len(support) != pool.topk_nonshared or any(i not in eligible for i in support):
        raise ValueError(f"invalid saved nonshared support {support}")
    router.acquire(boundary, support, task.train_loader.images, row_digests[boundary])
    bank_path = checkpoint.parent.parent / "router_bank.npz"
    router.save(bank_path, _file_sha256(checkpoint))
    report = _routing_validation(trainer, router, seen)
    log_progress(f"task={boundary} {router.profile.identity['mode']} validation={report['macro']['accuracy']:.4f} "
                 f"oracle={report['macro']['oracle_accuracy']:.4f}", component="runner")
    return dict(report, boundary=boundary, bank=str(bank_path.relative_to(run_root)))


def _run_tasks(
    trainer,
    tasks,
    learning: str,
    run_root: Path,
    *,
    router=None,
    row_digests=None,
) -> dict:
    """Train and evaluate every task in sequence for one learning mode."""

    accuracy_matrix: Dict[int, Dict[int, float]] = {}
    task_summaries: List[Dict[str, object]] = []
    artifact_roots: Dict[int, str] = {}
    checkpoint_paths: Dict[int, str] = {}
    routed_boundaries = []

    for task in tasks:
        log_progress(f"task={task.task_id} train start", component="runner")
        summary = trainer.train_task(task)
        # Reporting observes the run, so it never refreshes certificates.
        eval_results = trainer.evaluate_all_saved_supports(refresh_certificates=False)

        accuracy_matrix[task.task_id] = {
            eval_task_id: metrics["accuracy"]
            for eval_task_id, metrics in eval_results.items()
        }

        task_summaries.append(task_summary_row(summary))

        artifact_root = export_task_artifacts(trainer, task.task_id)
        checkpoint_root = run_root / f"task_{task.task_id}" / "checkpoints"
        checkpoint_path = save_checkpoint(
            trainer,
            task.task_id,
            root=checkpoint_root,
        )

        artifact_roots[task.task_id] = str(artifact_root)
        checkpoint_paths[task.task_id] = str(checkpoint_path)

        if router is not None:
            seen = tasks[:task.task_id + 1]
            routed_boundaries.append(_observe_routing(trainer, router, seen, row_digests, checkpoint_path, run_root))

        log_progress(
            f"task={task.task_id} train done accuracy={summary.accuracy:.4f} "
            f"support={summary.support_indices}",
            component="runner",
        )
        gc.collect()

    snapshot = build_run_snapshot(trainer)
    seen_accuracy = mean_seen_accuracy(accuracy_matrix)
    forgetting = mean_forgetting(accuracy_matrix)
    supports = support_sequence(trainer)
    swap_gains = best_swap_gains(trainer)
    rows = task_metric_rows(
        sorted(accuracy_matrix), seen_accuracy, forgetting, supports, swap_gains, task_summaries
    )

    export_run_artifacts(snapshot, run_root / "final")

    results = {
        "learning": learning,
        "accuracy_matrix": accuracy_matrix,
        "mean_seen_accuracy": seen_accuracy,
        "mean_forgetting": forgetting,
        "support_sequence": supports,
        "phi_trajectory": phi_trajectory(trainer),
        "best_swap_gains": swap_gains,
        "support_entropy_trajectory": support_entropy_trajectory(task_summaries),
        "task_summaries": task_summaries,
        "artifact_roots": artifact_roots,
        "checkpoint_paths": checkpoint_paths,
    }
    if router is not None:
        macros = [row["macro"] for row in routed_boundaries]
        results["routing"] = {
            "mode": router.profile.identity["mode"], "patch_size": trainer.cfg.patch_size,
            "centroids_per_support": router.profile.centroids_per_support,
            "split": "validation", "query": "zero",
            "boundaries": routed_boundaries, "sequence": _macro(macros[1:]) if len(macros) > 1 else None,
            "final": macros[-1] if macros else None,
        }

    write_run_records(run_root, results, rows)

    return results


class _SealedTest:
    def __init__(self, loader):
        self.batch_size = loader.batch_size
        self.batches = len(loader)

    def __len__(self):
        return self.batches

    def __iter__(self):
        raise RuntimeError("class-IL training cannot iterate a pair-specific test loader")


def _prepare_class_il_tasks(cfg, tasks):
    query = np.zeros(cfg.composer.query_dim, np.float32)
    for task in tasks:
        for loader in (task.train_loader, task.validation_loader):
            y = loader.targets
            require(y.shape[1] == 10 and np.all(y.sum(axis=1) == 1)
                    and np.isin(y.argmax(axis=1), task.classes).all(), "expected global digit targets")
    return tuple(replace(task, task_query=query, test_loader=_SealedTest(task.test_loader)) for task in tasks)


def _validation_completion(trainer, task):
    with preserve_reporting_state(trainer):
        return trainer.evaluate_task(task.task_id, split="validation", refresh_certificates=False)


def _test_population():
    from keras.utils import get_file

    digest = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
    path = get_file(fname="mnist.npz", origin="https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
                    file_hash=digest)
    require(_file_sha256(path) == digest, "unexpected MNIST archive")
    with np.load(path, allow_pickle=False) as bundle:
        raw, labels = bundle["x_test"], bundle["y_test"]
    require(fingerprint(raw) == "82a82f8ead756d5f9c0c45f2d613cf64518fd860bb0b398e921e6db4c20b0788"
            and fingerprint(labels) == "a508fe80b698ae864a8cbadfeb4b35958ed1c5ba8ebb8fbc2b470a96e5b35843",
            "unexpected MNIST test rows")
    return raw, labels, np.random.default_rng(0).permutation(len(labels))


def _evaluate_class_il(trainer, bank, boundary, population, *, work=None):
    raw, labels, order = population
    seen = labels // 2 <= boundary
    ids = order[seen[order]]
    require(np.array_equal(np.sort(ids), np.flatnonzero(seen)), "missing or duplicate held-out rows")
    key = jax.random.fold_in(jax.random.PRNGKey(0), boundary)
    parts = []
    catalogue = tuple(sorted(bank.supports))
    for batch, start in enumerate(range(0, len(ids), trainer.cfg.batch_size)):
        mixed = raw[ids[start:start + trainer.cfg.batch_size]]
        probs, logits, decision = _class_il_output(trainer, bank, mixed, jax.random.fold_in(key, batch), work)
        require(decision.catalogue == catalogue, "wrong support axis")
        parts.append((decision.choices, decision.margins, logits, probs.argmax(axis=1).astype(np.int8)))
    choices, margins, logits, predicted = map(np.concatenate, zip(*parts))
    return dict(original_row=ids, label=labels[ids], catalogue=np.asarray(catalogue),
                catalogue_owner=np.asarray([bank.supports.index(s) for s in catalogue]),
                choice=choices, margin=margins, logits=logits, prediction=predicted)


def _class_il_metrics(arrays, previous):
    """Score mixed outputs. Previous entries contain the earlier acquisition and peak accuracies."""
    labels, logits, pred = (arrays[name] for name in ("label", "logits", "prediction"))
    own = arrays["catalogue_owner"][arrays["choice"]] == labels // 2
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
        mask = labels // 2 == j
        require(mask.any(), "missing test pair", pair=j)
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
    return row, pairs


def _run_class_il(trainer, tasks, router, digests, root, runtime):
    state = trainer.persistent_state
    records, rows = [], []
    summary = dict(status="running", run_id=trainer.run_id, protocol=trainer.experiment_metadata,
                   config=trainer.cfg.to_dict(), runtime=runtime, boundaries=records, row_digests=digests,
                   work={}, accuracy_matrix=[], nll_matrix=[])

    inference_work = dict(test_batches=0, test_observations=0, padding_rows=0)

    def work_counts():
        return dict(main_updates=state.global_step, adam_count=adam_count(trainer.opt_state),
                    teacher_rollout_updates=sum(int(v.get("rollout_update_invocations", 0))
                                                for v in state.timing_summaries.values()),
                    **inference_work)

    try:
        require(not len(trainer.selector_bank) and state.global_step == adam_count(trainer.opt_state) == 0,
                "expected fresh teacher and optimizer")
        population = _test_population()
        expected_updates = 0
        for task in tasks:
            t = task.task_id
            summary["active_boundary"] = t
            log_progress(f"task={t} train start", component="runner")
            trainer.train_task(task, completion_reporter=_validation_completion)
            expected_updates += len(task.train_loader) * trainer.cfg.epochs_per_task
            require(state.global_step == adam_count(trainer.opt_state) == expected_updates, "optimizer count mismatch")
            folder = root / f"task_{t}"
            checkpoint = save_checkpoint(trainer, t, root=folder / "checkpoints")
            digest = _file_sha256(checkpoint)
            prefix = _saved_supports(state, trainer.cfg.column_pool, t)
            support = prefix[-1]
            require(router.supports == prefix[:-1], "earlier support changed")
            if support in router.supports:
                summary["duplicate_support"] = dict(support=support, first_boundary=prefix.index(support), boundary=t,
                                                    checkpoint=str(checkpoint.relative_to(root)))
                raise ValueError(f"duplicate whole support {support} at boundary {t}")
            before = learning_state_signature(trainer)
            queries = fingerprint(trainer._task_queries)
            prior = router.entry_digest()
            router.acquire(t, support, task.train_loader.images, digests[t])
            require(prior == router.entry_digest(prefix[:-1]), "earlier prototypes changed")
            bank_path = folder / f"router_bank_{router.profile.identity['mode']}.npz"
            router.save(bank_path, digest)
            restored = Router.load(bank_path, profile=router.profile, history=router.history,
                                   supports=prefix, checkpoint_sha256=digest)
            entries = router.entry_digest()
            require(entries == restored.entry_digest(), "saved bank differs from live bank")
            with preserve_reporting_state(trainer):
                arrays = _evaluate_class_il(trainer, router, t, population, work=inference_work)
            require(learning_state_signature(trainer) == before and fingerprint(trainer._task_queries) == queries
                    and router.entry_digest() == entries, "boundary observation changed learning state")
            row, pairs = _class_il_metrics(arrays, records)
            require(inference_work["test_observations"] == row["examples"] + sum(r["examples"] for r in rows),
                    "model observation count differs from held-out coverage")
            if len(tasks) == 5:
                require(row["examples"] == (2115, 4157, 6031, 8017, 10000)[t], "test coverage mismatch")
            path = folder / "test_predictions.npz"
            np.savez_compressed(path, **arrays)
            records.append(dict(boundary=t, global_step=state.global_step, nonshared=support, phi=trainer.current_phi,
                                params_revision=state.params_revision, roles_revision=state.roles_revision,
                                teacher_boundary_support=state.boundary_support[t], pairs=pairs,
                                checkpoint=dict(path=str(checkpoint.relative_to(root)), sha256=digest),
                                bank=dict(path=str(bank_path.relative_to(root)), sha256=_file_sha256(bank_path),
                                          entry=router.fit_record(support)), predictions=str(path.relative_to(root)),
                                test_row_ids_sha256=fingerprint(arrays["original_row"]), learning_state_sha256=before))
            rows.append(row)
            summary["accuracy_matrix"].append([p["accuracy"] for p in pairs])
            summary["nll_matrix"].append([p["nll"] for p in pairs])
            summary.update(work=work_counts(), final=row)
            if t == len(tasks) - 1:
                confusion = np.zeros((10, 10), dtype=np.int64)
                np.add.at(confusion, (arrays["label"], arrays["prediction"]), 1)
                require(confusion.sum() == row["examples"] and confusion.trace() == row["correct"], "invalid confusion")
                summary.update(status="complete" if len(tasks) == 5 else "prefix_complete", final_confusion=confusion,
                               final_recall_by_digit=[float(confusion[d, d] / v) if v else None
                                                      for d, v in enumerate(confusion.sum(axis=1))],
                               headline=dict(examples=row["examples"], correct=row["correct"],
                                             micro_accuracy=row["accuracy"], micro_nll=row["nll"]),
                               sequence_macro={k: float(np.mean([r["macro_" + k] for r in rows[1:]])) if t else None
                                               for k in ("accuracy", "nll")})
                del summary["active_boundary"]
            write_run_records(root, summary, rows)
            log_progress(f"task={t} train done routed test accuracy={row['accuracy']:.4f} support={support}",
                         component="runner")
    except BaseException as exc:
        try:
            boundary = summary.get("active_boundary", max(0, len(records) - 1))
            summary.update(status="incomplete", active_boundary=boundary, error=f"{type(exc).__name__}: {exc}",
                           work=work_counts())
            if "rollout_update_invocations" not in state.timing_summaries.get(boundary, {}):
                summary["partial_teacher_work_unknown"] = True
            write_run_records(root, summary, rows)
        except Exception:
            pass
        raise
    log_progress(f"run complete id={trainer.run_id} dir={root}", component="runner")
    return summary


## Main entry point
def run_experiment(
    cfg,
    *,
    learning: str = LEARNING,
    tasks_limit: int | None = TASKS_LIMIT,
    plots_dir: str | None = None,
    validation_fraction: float = VALIDATION_FRACTION,
):
    protocol = "taskIL" if cfg.task_local_heads else "classIL"
    runtime = log_runtime()
    run_id = f"SMNIST_{protocol}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    router = None
    if ROUTER_MODE is not None and (not cfg.task_local_heads or learning == "backprop"):
        profile = router_profile(ROUTER_MODE, cfg.patch_size, seed=cfg.seed, centroids_per_support=PROTOTYPES_PER_SUPPORT)
        router = Router(profile, run_id)
    row_digests = {} if router is not None else None
    tasks = build_split_mnist_tasks(cfg, limit=tasks_limit, validation_fraction=validation_fraction,
                                    row_digests=row_digests)
    if not cfg.task_local_heads:
        tasks = _prepare_class_il_tasks(cfg, tasks)
    log_progress(f"loaded {len(tasks)} Split-MNIST tasks", component="runner")
    cfg, run_output_root = prepare_run_root(cfg, run_id)
    meta = {"validation_fraction": validation_fraction}
    if not cfg.task_local_heads:
        meta.update(protocol="split_mnist_end_to_end_class_il_v1", learning=learning,
                    training_support="teacher", test_support="image_only", composer_query="zero",
                    readout="global_ten_way", model_seed=cfg.seed, evaluation_seed=0,
                    router_mode=ROUTER_MODE, prototypes_per_support=PROTOTYPES_PER_SUPPORT, shell_edit_mode=SHELL_EDIT_MODE)
    _, trainer = build_trainer(cfg, tasks, learning, run_id=run_id, experiment_metadata=meta)
    if SHELL_EDIT_MODE == ROLE_RELABEL:
        trainer.enable_shell_relabelling()
    if not cfg.task_local_heads:
        results = _run_class_il(trainer, tasks, router, row_digests, run_output_root, runtime)
        return dict(cfg=cfg, results=results, run_id=run_id, run_output_root=run_output_root,
                    summary_path=run_output_root / "run_summary.json", table_path=run_output_root / "task_summary.csv")

    run_plots_dir = Path(plots_dir) if plots_dir else run_output_root / "plots"
    results = _run_tasks(trainer, tasks, learning, run_output_root, router=router, row_digests=row_digests)
    plot_sequential_run(results, run_plots_dir)

    log_progress(
        f"run complete id={run_id} dir={run_output_root}", component="runner"
    )

    return {
        "cfg": cfg,
        "results": results,
        "run_id": run_id,
        "run_output_root": run_output_root,
        "selector_state_root": cfg.selector_state_path(),
        "plots_dir": run_plots_dir,
        "summary_path": run_output_root / "run_summary.json",
        "table_path": run_output_root / "task_summary.csv",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    cfg = override(make_hibacaml_config(MODE), **{**OVERRIDES, "seed": args.seed, "task_local_heads": PROTOCOL == "task_il"})
    if not cfg.task_local_heads:
        require_production_runtime()
    return run_experiment(cfg, learning=LEARNING)


if __name__ == "__main__":
    main()
