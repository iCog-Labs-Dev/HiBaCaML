"""Train a global 26-class model on five groups or thirteen consecutive pairs of EMNIST letters."""

import argparse
from datetime import datetime, timezone

import numpy as np

from hibacaml import build_split_mnist_tasks, build_trainer, make_hibacaml_config, override, prepare_run_root
from hibacaml.control.router import Router
from hibacaml.control.shells import ROLE_RELABEL, SLOT_SWAP
from hibacaml.control.support import default_nonshared_support
from hibacaml.data.benchmarks import load_benchmark_arrays
from hibacaml.data.mnist import DESKEWED_EXTENDED_TANGENT, router_profile
from hibacaml.experiment import log_runtime, require_production_runtime
from hibacaml.reporting import save_checkpoint, write_run_records
from hibacaml.reporting.class_il import (
    class_il_metrics, class_owners, cohort_row_ids, groups_for_labels, make_test_population,
)
from hibacaml.reporting.integrity import fingerprint, learning_state_signature, preserve_reporting_state, require
from hibacaml.reporting.logger import log_progress
from hibacaml.training.routed import (
    file_sha256, predict_rows, prepare_class_il_tasks, saved_supports, score_transfer_rows, validation_completion,
)
from hibacaml.training.trainer import adam_count

SCHEDULE = "five_groups"  # five_groups or thirteen_pairs
GROUPS = {
    "five_groups": tuple(tuple(range(a, b)) for a, b in ((0, 5), (5, 10), (10, 15), (15, 20), (20, 26))),
    "thirteen_pairs": tuple((i, i + 1) for i in range(0, 26, 2)),
}

LEARNING = "backprop"
ROUTER_MODE = DESKEWED_EXTENDED_TANGENT
PROTOTYPES_PER_SUPPORT = 20
SHELL_EDIT_MODE = SLOT_SWAP
VALIDATION_FRACTION = 0.10

OVERRIDES = {
    "column_pool__total_columns": 20,
    "column_pool__shared_count": 2,
    "column_pool__adaptive_count": 15,
    "column_pool__reserve_count": 3,
    "column_pool__topk_nonshared": 3,
    "column_pool__memory_dim": 8,
    "column_pool__shell_sizes": (4, 6, 8),
    "column_pool__kernel_depth": 2,
    "composer__hidden_dim": 64,
    "epochs_per_task": 5,
    "batch_size": 1024,
    "optimizer_lr": 0.001,
    "weight_decay": 0.05,
    "patch_size": (28, 28),
    "exact_search__static_support_batch_size": 32,
    "exact_search__neighbor_support_batch_size": 32,
    "exact_search__boundary_current_data_batch_size": 128,
    "exact_search__rollout_train_data_batch_size": 128,
    "exact_search__boundary_worst_old_data_batch_size": 128,
    "exact_search__boundary_mixed_old_data_batch_size": 128,
    "exact_search__local_swap_audit_data_batch_size": 128,
    "exact_search__demotion_audit_data_batch_size": 128,
}


def _evaluate_class_il(trainer, bank, boundary, population, *, owners=None, work=None):
    if owners is None:
        owners = class_owners(trainer.experiment_metadata["class_groups"], trainer.cfg.output_dim)
    _, labels, order = population
    ids = cohort_row_ids(order, groups_for_labels(owners, labels) <= boundary)
    return predict_rows(trainer, bank, population, ids, boundary, work=work)


def _transfer_score(trainer, population, owners, group, *, support=None, bank=None, work=None):
    _, labels, order = population
    ids = cohort_row_ids(order, groups_for_labels(owners, labels) == group)
    return score_transfer_rows(trainer, population, ids, group, support=support, bank=bank, work=work)


def _run_class_il(trainer, tasks, router, digests, root, runtime, population):
    state = trainer.persistent_state
    protocol = trainer.experiment_metadata
    groups = protocol["class_groups"]
    owners = class_owners(groups, trainer.cfg.output_dim)
    records, rows = [], []
    summary = dict(status="running", run_id=trainer.run_id, protocol=protocol,
                   config=trainer.cfg.to_dict(), runtime=runtime, boundaries=records, row_digests=digests,
                   work={}, accuracy_matrix=[], nll_matrix=[], last_trained_boundary=None,
                   last_evaluated_boundary=None)

    inference_work = dict(test_batches=0, test_observations=0, padding_rows=0)
    transfer_work = inference_work.copy()
    transfer = {}
    summary["forward_transfer"] = transfer
    previous_arrays = None
    used_columns = set()
    reuse_count = 0

    def work_counts():
        return dict(main_updates=state.global_step, adam_count=adam_count(trainer.opt_state),
                    teacher_rollout_updates=sum(int(v.get("rollout_update_invocations", 0))
                                                for v in state.timing_summaries.values()),
                    forward_transfer=dict(transfer_work), **inference_work)

    try:
        require(not len(trainer.selector_bank) and state.global_step == adam_count(trainer.opt_state) == 0,
                "expected fresh teacher and optimizer")
        initial = default_nonshared_support(trainer.cfg)
        before = learning_state_signature(trainer)
        with preserve_reporting_state(trainer):
            for j in range(1, len(tasks)):
                transfer[j] = dict(initial=_transfer_score(trainer, population, owners, j, support=initial,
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
                arrays = _evaluate_class_il(trainer, router, t, population, owners=owners, work=inference_work)
                if t + 1 < len(tasks):
                    term = transfer[t + 1]
                    pre = _transfer_score(trainer, population, owners, t + 1, bank=router, work=transfer_work)
                    require(pre["examples"] == term["initial"]["examples"], "forward-transfer population mismatch")
                    term.update(before_training=pre, difference_pp=100 * (pre["accuracy"] - term["initial"]["accuracy"]))
            require(learning_state_signature(trainer) == before and fingerprint(trainer._task_queries) == queries
                    and router.entry_digest() == entries, "boundary observation changed learning state")
            row, pairs = class_il_metrics(arrays, records, owners=owners, previous_arrays=previous_arrays)
            previous_arrays = {k: arrays[k] for k in ("original_row", "label", "prediction")}
            reused = sorted(used_columns.intersection(support))
            used_columns.update(support)
            reuse_count += len(reused)
            row.update(learned_classes=sum(map(len, groups[:t + 1])), reused_assignments=reuse_count)
            terms = [transfer[j]["difference_pp"] for j in range(1, t + 1)]
            row["forward_transfer_pp"] = float(np.mean(terms)) if terms else None
            require(inference_work["test_observations"] == row["examples"] + sum(r["examples"] for r in rows),
                    "model observation count differs from held-out coverage")
            path = folder / "test_predictions.npz"
            np.savez_compressed(path, **arrays)
            records.append(dict(boundary=t, global_step=state.global_step, nonshared=support, phi=trainer.current_phi,
                                reused_nonshared=reused, learned_classes=row["learned_classes"],
                                selection_policy="fixed_initial" if t == 0 else "teacher",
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
            final_boundary = t == len(tasks) - 1
            letter_milestone = row["learned_classes"] in (10, 20, 26)
            if final_boundary or letter_milestone:
                nclasses = trainer.cfg.output_dim
                confusion = np.zeros((nclasses, nclasses), dtype=np.int64)
                np.add.at(confusion, (arrays["label"], arrays["prediction"]), 1)
                require(confusion.sum() == row["examples"] and confusion.trace() == row["correct"], "invalid confusion")
                recall = [float(confusion[d, d] / v) if v else None for d, v in enumerate(confusion.sum(axis=1))]
                if letter_milestone:
                    records[-1]["recall_by_class"] = recall
            if final_boundary:
                summary.update(status="complete" if len(tasks) == len(groups) else "prefix_complete",
                               final_confusion=confusion, final_recall_by_class=recall,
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
            if boundary > 0 and "rollout_update_invocations" not in state.timing_summaries.get(boundary, {}):
                summary["partial_teacher_work_unknown"] = True
            write_run_records(root, summary, rows)
        except Exception:
            pass
        raise
    log_progress(f"run complete id={trainer.run_id} dir={root}", component="runner")
    return summary


def run_experiment(cfg, *, tasks_limit=None, validation_fraction=VALIDATION_FRACTION):
    runtime = log_runtime()
    groups = GROUPS[SCHEDULE]
    run_id = f"SEMNIST_LETTERS_{SCHEDULE}_classIL_seed{cfg.seed}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    profile = router_profile(ROUTER_MODE, cfg.patch_size, seed=cfg.seed, centroids_per_support=PROTOTYPES_PER_SUPPORT)
    router = Router(profile, run_id)
    arrays = load_benchmark_arrays("emnist_letters")
    population = make_test_population(*arrays[2:])
    digests = {}
    tasks = build_split_mnist_tasks(
        cfg, arrays=arrays, class_groups=groups, limit=tasks_limit, validation_fraction=validation_fraction,
        row_digests=digests, zero_query=True, per_class_split=True,
    )
    tasks = prepare_class_il_tasks(cfg, tasks)
    meta = dict(protocol="split_mnist_end_to_end_class_il_v1", dataset="emnist_letters", schedule=SCHEDULE,
                class_groups=[list(group) for group in groups], validation_fraction=validation_fraction,
                learning=LEARNING, model_seed=cfg.seed, evaluation_seed=0, readout="global_softmax",
                output_dim=cfg.output_dim, training_support="teacher", test_support="image_only", composer_query="zero",
                initial_support_policy="fixed_initial", router_mode=ROUTER_MODE,
                prototypes_per_support=PROTOTYPES_PER_SUPPORT, shell_edit_mode=SHELL_EDIT_MODE,
                forward_transfer_baseline=dict(state="initial", nonshared=list(default_nonshared_support(cfg))),
                data_sha256={key: fingerprint(value) for key, value in
                             zip(("train_images", "train_labels", "test_images", "test_labels"), arrays)})
    del arrays
    log_progress(f"loaded {len(tasks)} tasks from {meta['dataset']}", component="runner")
    cfg, root = prepare_run_root(cfg, run_id)
    _, trainer = build_trainer(cfg, tasks, LEARNING, run_id=run_id, experiment_metadata=meta)
    if SHELL_EDIT_MODE == ROLE_RELABEL:
        trainer.enable_shell_relabelling()
    results = _run_class_il(trainer, tasks, router, digests, root, runtime, population)
    return dict(cfg=cfg, results=results, run_id=run_id, run_output_root=root,
                summary_path=root / "run_summary.json", table_path=root / "task_summary.csv")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    cfg = override(make_hibacaml_config(), **dict(OVERRIDES, seed=args.seed, task_local_heads=False,
                                                  num_tasks=len(GROUPS[SCHEDULE]), global_classes=26))
    require_production_runtime()
    return run_experiment(cfg)


if __name__ == "__main__":
    main()
