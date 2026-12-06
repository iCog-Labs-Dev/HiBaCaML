"""Split-MNIST experiment runner for HiBaCaML."""

from __future__ import annotations
import argparse
import ast
import csv
import gc
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import jax
import numpy as np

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
from hibacaml.control.shells import SLOT_SWAP, ROLE_RELABEL
from hibacaml.training.trainer import adam_count
from hibacaml.experiment import log_runtime, require_production_runtime
from hibacaml.control.router import Router, canonical_support
from hibacaml.control.support import default_nonshared_support
from hibacaml.data.benchmarks import load_benchmark_arrays
from hibacaml.data.common import TASK_CLASS_PAIRS
from hibacaml.data.mnist import (
    DESKEWED_EXTENDED_TANGENT, SHIFT_ROTATION_TANGENT, ROUTER_HISTORIES, normalize_images, router_profile,
)
from hibacaml.reporting.integrity import fingerprint, learning_state_signature, preserve_reporting_state, require
from hibacaml.reporting.class_il import class_il_metrics, cohort_row_ids, make_test_population
from hibacaml.training.routed import (
    file_sha256, group_predictions, predict_support, prepare_class_il_tasks, saved_supports,
    validation_completion, predict_rows, score_transfer_rows,
    # Public reload API used by analysis scripts and the support-router guide.
    load_routed_model as load_routed_model, predict_routed as predict_routed,
)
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
            images = normalize_images(raw)
            batch_key = jax.random.fold_in(key, start // loader.batch_size)
            own = predict_support(trainer, images, supplied, batch_key)
            chosen = group_predictions(trainer, images, decision, batch_key,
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
    router.save(bank_path, file_sha256(checkpoint))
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


def _evaluate_class_il(trainer, bank, boundary, population, *, work=None):
    _, labels, order = population
    ids = cohort_row_ids(order, labels // 2 <= boundary)
    return predict_rows(trainer, bank, population, ids, boundary, work)


def _transfer_score(trainer, population, group, *, support=None, bank=None, work=None):
    _, labels, order = population
    ids = cohort_row_ids(order, labels // 2 == group)
    return score_transfer_rows(trainer, population, ids, group, support=support, bank=bank, work=work)


def _run_class_il(trainer, tasks, router, digests, root, runtime, population):
    state = trainer.persistent_state
    protocol = trainer.experiment_metadata
    benchmark = protocol["initial_support_policy"] == "fixed_initial"
    records, rows = [], []
    summary = dict(status="running", run_id=trainer.run_id, protocol=protocol,
                   config=trainer.cfg.to_dict(), runtime=runtime, boundaries=records, row_digests=digests,
                   work={}, accuracy_matrix=[], nll_matrix=[], last_trained_boundary=None,
                   last_evaluated_boundary=None)

    inference_work = dict(test_batches=0, test_observations=0, padding_rows=0)
    transfer_work = inference_work.copy()
    transfer = {}
    if benchmark:
        summary["forward_transfer"] = transfer
    previous_arrays = None
    used_columns = set()
    reuse_count = 0

    def work_counts():
        return dict(main_updates=state.global_step, adam_count=adam_count(trainer.opt_state),
                    teacher_rollout_updates=sum(int(v.get("rollout_update_invocations", 0))
                                                for v in state.timing_summaries.values()),
                    **inference_work, **({"forward_transfer": dict(transfer_work)} if benchmark else {}))

    try:
        require(not len(trainer.selector_bank) and state.global_step == adam_count(trainer.opt_state) == 0,
                "expected fresh teacher and optimizer")
        if benchmark:
            initial = default_nonshared_support(trainer.cfg)
            before = learning_state_signature(trainer)
            with preserve_reporting_state(trainer):
                for j in range(1, len(tasks)):
                    transfer[j] = dict(initial=_transfer_score(trainer, population, j, support=initial,
                                                              work=transfer_work))
            require(learning_state_signature(trainer) == before, "initial transfer scoring changed learning state")
            trainer.exact_search.install_fixed_initial()
        expected_updates = 0
        for task in tasks:
            t = task.task_id
            summary["active_boundary"] = t
            log_progress(f"task={t} train start", component="runner")
            trainer.train_task(task, completion_reporter=validation_completion)
            expected_updates += len(task.train_loader) * trainer.cfg.epochs_per_task
            require(state.global_step == adam_count(trainer.opt_state) == expected_updates, "optimizer count mismatch")
            summary["last_trained_boundary"] = t
            folder = root / f"task_{t}"
            checkpoint = save_checkpoint(trainer, t, root=folder / "checkpoints")
            digest = file_sha256(checkpoint)
            prefix = saved_supports(state, trainer.cfg.column_pool, t)
            support = prefix[-1]
            require(router.supports == prefix[:-1], "earlier support changed")
            if support in router.supports:
                summary["duplicate_support"] = dict(support=support, first_boundary=prefix.index(support), boundary=t,
                                                    checkpoint=str(checkpoint.relative_to(root)))
                raise ValueError(f"duplicate whole support {support} at boundary {t}")
            before = learning_state_signature(trainer)
            queries = fingerprint(trainer._task_queries)
            prior = router.entry_digest()
            provenance = {key: digests[t][key] for key in ("fit_rows_sha256", "validation_rows_sha256")}
            router.acquire(t, support, task.train_loader.images, provenance)
            require(prior == router.entry_digest(prefix[:-1]), "earlier prototypes changed")
            bank_path = folder / f"router_bank_{router.profile.identity['mode']}.npz"
            router.save(bank_path, digest)
            restored = Router.load(bank_path, profile=router.profile, history=router.history,
                                   supports=prefix, checkpoint_sha256=digest)
            entries = router.entry_digest()
            require(entries == restored.entry_digest(), "saved bank differs from live bank")
            with preserve_reporting_state(trainer):
                arrays = _evaluate_class_il(trainer, router, t, population, work=inference_work)
                if benchmark and t + 1 < len(tasks):
                    term = transfer[t + 1]
                    pre = _transfer_score(trainer, population, t + 1, bank=router, work=transfer_work)
                    require(pre["examples"] == term["initial"]["examples"], "forward-transfer population mismatch")
                    term.update(before_training=pre, difference_pp=100 * (pre["accuracy"] - term["initial"]["accuracy"]))
            require(learning_state_signature(trainer) == before and fingerprint(trainer._task_queries) == queries
                    and router.entry_digest() == entries, "boundary observation changed learning state")
            row, pairs = class_il_metrics(arrays, records, previous_arrays=previous_arrays)
            previous_arrays = {k: arrays[k] for k in ("original_row", "label", "prediction")}
            reused = sorted(used_columns.intersection(support))
            used_columns.update(support)
            reuse_count += len(reused)
            row.update(learned_classes=2 * (t + 1), reused_assignments=reuse_count)
            if benchmark:
                terms = [transfer[j]["difference_pp"] for j in range(1, t + 1)]
                row["forward_transfer_pp"] = float(np.mean(terms)) if terms else None
            require(inference_work["test_observations"] == row["examples"] + sum(r["examples"] for r in rows),
                    "model observation count differs from held-out coverage")
            path = folder / "test_predictions.npz"
            np.savez_compressed(path, **arrays)
            records.append(dict(boundary=t, global_step=state.global_step, nonshared=support, phi=trainer.current_phi,
                                reused_nonshared=reused, learned_classes=row["learned_classes"],
                                selection_policy="fixed_initial" if benchmark and t == 0 else "teacher",
                                teacher_rollout_updates=int(state.timing_summaries.get(t, {}).get("rollout_update_invocations", 0)),
                                params_revision=state.params_revision, roles_revision=state.roles_revision,
                                teacher_boundary_support=state.boundary_support[t], pairs=pairs,
                                checkpoint=dict(path=str(checkpoint.relative_to(root)), sha256=digest),
                                bank=dict(path=str(bank_path.relative_to(root)), sha256=file_sha256(bank_path),
                                          entry=router.fit_record(support)), predictions=str(path.relative_to(root)),
                                test_row_ids_sha256=fingerprint(arrays["original_row"]), learning_state_sha256=before))
            rows.append(row)
            summary["accuracy_matrix"].append([p["accuracy"] for p in pairs])
            summary["nll_matrix"].append([p["nll"] for p in pairs])
            summary.update(work=work_counts(), final=row, last_evaluated_boundary=t)
            if t == len(tasks) - 1:
                confusion = np.zeros((10, 10), dtype=np.int64)
                np.add.at(confusion, (arrays["label"], arrays["prediction"]), 1)
                require(confusion.sum() == row["examples"] and confusion.trace() == row["correct"], "invalid confusion")
                recall = [float(confusion[d, d] / v) if v else None for d, v in enumerate(confusion.sum(axis=1))]
                summary.update(status="complete" if len(tasks) == len(TASK_CLASS_PAIRS) else "prefix_complete",
                               final_confusion=confusion, final_recall_by_class=recall, final_recall_by_digit=recall,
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
            if not (benchmark and boundary == 0) and "rollout_update_invocations" not in state.timing_summaries.get(boundary, {}):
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
    benchmark = not cfg.task_local_heads and learning == "backprop"
    seed_suffix = f"_seed{cfg.seed}" if benchmark else ""
    run_id = f"SMNIST_{protocol}{seed_suffix}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    router = None
    if ROUTER_MODE is not None and (not cfg.task_local_heads or learning == "backprop"):
        profile = router_profile(ROUTER_MODE, cfg.patch_size, seed=cfg.seed, centroids_per_support=PROTOTYPES_PER_SUPPORT)
        router = Router(profile, run_id)
    row_digests = {} if router is not None else None
    task_args = dict(limit=tasks_limit, validation_fraction=validation_fraction, row_digests=row_digests)
    meta = {"validation_fraction": validation_fraction}
    if cfg.task_local_heads:
        tasks = build_split_mnist_tasks(cfg, **task_args)
    else:
        arrays = load_benchmark_arrays("mnist")
        population = make_test_population(*arrays[2:])
        tasks = build_split_mnist_tasks(cfg, arrays=arrays, zero_query=True, **task_args)
        tasks = prepare_class_il_tasks(cfg, tasks)
        meta.update(protocol="split_mnist_end_to_end_class_il_v1", learning=learning, dataset="mnist", schedule="pairs",
                    class_groups=[list(pair) for pair in TASK_CLASS_PAIRS], output_dim=cfg.output_dim,
                    data_sha256={key: fingerprint(array) for key, array in
                                 zip(("train_images", "train_labels", "test_images", "test_labels"), arrays)},
                    initial_support_policy="fixed_initial" if benchmark else "teacher",
                    training_support="teacher", test_support="image_only", composer_query="zero",
                    readout="global_ten_way", model_seed=cfg.seed, evaluation_seed=0, router_mode=ROUTER_MODE,
                    prototypes_per_support=PROTOTYPES_PER_SUPPORT, shell_edit_mode=SHELL_EDIT_MODE)
        if benchmark:
            meta["forward_transfer_baseline"] = dict(state="initial", nonshared=list(default_nonshared_support(cfg)))
        del arrays
    log_progress(f"loaded {len(tasks)} Split-MNIST tasks", component="runner")
    cfg, run_output_root = prepare_run_root(cfg, run_id)
    _, trainer = build_trainer(cfg, tasks, learning, run_id=run_id, experiment_metadata=meta)
    if SHELL_EDIT_MODE == ROLE_RELABEL:
        trainer.enable_shell_relabelling()
    if not cfg.task_local_heads:
        results = _run_class_il(trainer, tasks, router, row_digests, run_output_root, runtime, population)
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
    settings = dict(OVERRIDES, seed=args.seed, task_local_heads=PROTOCOL == "task_il",
                    num_tasks=len(TASK_CLASS_PAIRS), global_classes=10)
    cfg = override(make_hibacaml_config(), **settings)
    if not cfg.task_local_heads:
        require_production_runtime()
    return run_experiment(cfg, learning=LEARNING)


if __name__ == "__main__":
    main()
