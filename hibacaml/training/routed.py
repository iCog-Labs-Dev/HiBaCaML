"""Reload a checkpoint–bank pair and score specified rows using image-only inference."""

import hashlib
import json
import pickle
from dataclasses import is_dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from fabricpc.graph_initialization.state_initializer import FeedforwardStateInit

from hibacaml.config import HiBaCaMLConfig
from hibacaml.control.replay_bank import SelectorBank
from hibacaml.control.router import Router
from hibacaml.data.mnist import normalize_images, router_profile
from hibacaml.graph import create_hibacaml_structure
from hibacaml.reporting.export import write_run_records
from hibacaml.reporting.integrity import preserve_reporting_state
from hibacaml.reporting.logger import log_progress
from hibacaml.training.backprop import HiBaCaMLBackpropTrainer
from hibacaml.training.pc import HiBaCaMLPCInference, HiBaCaMLPCTrainer
from hibacaml.training.shared import build_single_support_clamps


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _saved_config(values, template):
    if isinstance(template, HiBaCaMLConfig) and "global_classes" not in values:
        values = dict(values, global_classes=10)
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
    record = summary["boundaries"][boundary]
    meta = summary["protocol"]
    cfg = _saved_config(summary["config"], HiBaCaMLConfig())
    with (root / record["checkpoint"]["path"]).open("rb") as stream:
        payload = pickle.load(stream)
    profile = router_profile(meta["router_mode"], cfg.patch_size, seed=cfg.seed,
                             centroids_per_support=meta.get("prototypes_per_support", 20))
    bank = Router.load(root / record["bank"]["path"], profile=profile, history=summary["run_id"])
    graph = create_hibacaml_structure(cfg, HiBaCaMLPCInference(eta_infer=cfg.eta_infer, infer_steps=cfg.infer_steps),
                                      graph_state_initializer=FeedforwardStateInit(), shared_k_connectivity="dense")
    trainer_cls = {"backprop": HiBaCaMLBackpropTrainer, "pc": HiBaCaMLPCTrainer}[meta.get("learning", "backprop")]
    trainer = trainer_cls(cfg, graph, payload["params"], opt_state=payload["opt_state"],
                          persistent_state=payload["persistent_state"], emit_run_artifacts=False,
                          selector_bank=SelectorBank(root), experiment_metadata=meta, run_id=summary["run_id"])
    return trainer, bank


def predict_support(trainer, images, support, key):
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
    return np.concatenate(parts)


def group_predictions(trainer, images, decision, key, *, known_support=None, known_probs=None):
    
    probabilities = np.empty((len(images), trainer.cfg.output_dim), dtype=np.float32)
    for index, support in enumerate(decision.catalogue):
        positions = np.flatnonzero(decision.choices == index)
        if len(positions):
            probabilities[positions] = (known_probs[positions] if support == known_support else
                                        predict_support(trainer, images[positions], support, key))
    return probabilities


def _class_il_output(trainer, bank, raw, key, work=None):
    """Image-only inference. Scatter the graph output and pre-softmax branch sum into input order."""
    
    cfg, graph = trainer.cfg, trainer.structure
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
            x = normalize_images(raw[ids])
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
            logits[ids] = pooled.astype(np.float64) + (cfg.composer.scale * correction).astype(np.float32)
            probs[ids] = probability
    return probs, logits, decision


def predict_routed(trainer, router, raw_images, key):
    """Image-only prediction. Return probabilities in input order and the routing decision."""
    
    if not trainer.cfg.task_local_heads:
        probs, _, decision = _class_il_output(trainer, router, raw_images, key)
        return probs, decision
    decision = router.route(raw_images)
    images = normalize_images(np.asarray(raw_images))
    return group_predictions(trainer, images, decision, key), decision


class _SealedTest:
    """Size of a pair-specific test loader, without its data: nothing in training can iterate it."""

    def __init__(self, loader):
        self.batch_size = loader.batch_size
        self.batches = len(loader)

    def __len__(self):
        return self.batches


def prepare_class_il_tasks(cfg, tasks):
    query = np.zeros(cfg.composer.query_dim, np.float32)
    return tuple(replace(task, task_query=query, test_loader=_SealedTest(task.test_loader)) for task in tasks)


def stop_on_duplicate(summary, rows, root, support, owner, boundary, checkpoint, work):
    """A repeated whole support has no distinct router entry: keep completed outputs and stop."""
    
    summary.update(status="incomplete", work=work,
                   duplicate_support=dict(support=support, first_boundary=owner, boundary=boundary,
                                          checkpoint=str(checkpoint.relative_to(root))))
    write_run_records(root, summary, rows)
    log_progress(f"task={boundary} repeats whole support {support} of task={owner}; run incomplete",
                 component="runner")
    return summary


def validation_completion(trainer, task):
    with preserve_reporting_state(trainer):
        return trainer.evaluate_task(task.task_id, split="validation", refresh_certificates=False)


def predict_rows(trainer, bank, population, ids, boundary, work=None):
    """Return row-aligned predictions for an explicitly selected cohort."""
    
    raw, labels, _ = population
    key = jax.random.fold_in(jax.random.PRNGKey(0), boundary)
    parts = []
    catalogue = tuple(sorted(bank.supports))
    for batch, start in enumerate(range(0, len(ids), trainer.cfg.batch_size)):
        mixed = raw[ids[start:start + trainer.cfg.batch_size]]
        probs, logits, decision = _class_il_output(trainer, bank, mixed, jax.random.fold_in(key, batch), work)
        parts.append((decision.choices, decision.margins, logits, probs.argmax(axis=1).astype(np.int8)))
    choices, margins, logits, predicted = map(np.concatenate, zip(*parts))
    return dict(original_row=ids, label=labels[ids], catalogue=np.asarray(catalogue),
                catalogue_owner=np.asarray([bank.supports.index(s) for s in catalogue]),
                choice=choices, margin=margins, logits=logits, prediction=predicted)


def score_transfer_rows(trainer, population, ids, group, *, support=None, bank=None, work=None):
    """Count correct predictions over the supplied future-task rows."""
    
    raw, labels, _ = population
    key = jax.random.fold_in(jax.random.PRNGKey(0), 0x465754)  # independent FWT evaluator stream
    key = jax.random.fold_in(key, group)
    size, correct = trainer.cfg.batch_size, 0
    for batch, start in enumerate(range(0, len(ids), size)):
        rows = ids[start:start + size]
        k = jax.random.fold_in(key, batch)
        if bank is None:
            probs = predict_support(trainer, normalize_images(raw[rows]), support, k)
            if work is not None:
                work["test_observations"] += len(rows)
                work["test_batches"] += 1
                work["padding_rows"] += size - len(rows)
        else:
            probs, _, _ = _class_il_output(trainer, bank, raw[rows], k, work)
        correct += int(np.count_nonzero(probs.argmax(axis=1) == labels[rows]))
    return dict(examples=len(ids), correct=correct, accuracy=correct / len(ids))
