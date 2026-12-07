"""Audited shell adaptation for Split-CIFAR (docs/COLUMN_REUSE_AND_SHELL_ADAPTATION.md)."""

from __future__ import annotations

import dataclasses
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from hibacaml.control.shells import ROLE_RELABEL, SLOT_SWAP
from hibacaml.control.certificates import shell_slices
from hibacaml.control.reuse import (
    HARM_CAP_PERCENT,
    collect_validation,
    decide,
    harm_check,
    score_family,
    teacher_objective,
)
from hibacaml.control.roles import (
    REGIONS,
    evidence_pairs,
    inhibited_log_precision,
    node_arrays,
    prune_trigger,
    relabel,
    slot_region,
    unit_scale_table,
    unit_usage,
)

from hibacaml.reporting.integrity import fingerprint, preserve_reporting_state
from hibacaml.reporting.logger import log_progress
from hibacaml.training.trainer import adam_state, with_moments

# Schedule (read through this module's globals at call time, so tests may shorten it).
AUDIT_EPOCHS = (5, 10, 15, 20, 25)
PROMOTION_START_EPOCH = 10
PRUNE_START_EPOCH = 10
ROUND_OUTER_LABEL = 3      # tier 3 -> 2 promotions in audit rounds
BOUNDARY_OUTER_LABEL = 2   # tier 2 -> 1 promotions in the final-epoch handoff round
PROMOTION_MIN_CONTEXTS = 2
INHIBITION_STRENGTHS = (0.30, 0.18, 0.08)
INHIBITION_DOSE = 10.0
INHIBITION_FLOOR = 0.25
PRUNE_WEAK_FRACTION = 0.10
PRUNE_SCORE_QUANTILE = 0.125
PRUNE_LOG_PRECISION = -4.0
USAGE_TAG = 0x55534147
PRUNE_PROBE_TAG = 0x50524F42
BOOTSTRAP_TAG = 0x424F4F54


def round_seed(*entropy: int) -> int:
    return int(np.random.SeedSequence([int(e) for e in entropy]).generate_state(1, dtype=np.uint64)[0])


def round_kind(task_id: int, epoch: int, *, epochs_per_task: int, task_count: int) -> Optional[str]:
    """`"round"` at audit epochs from T1; `"boundary"` at the final epoch of T1 up to the
    second-to-last task of this run (a prefix's terminal task gets no handoff round)."""
    if task_id < 1:
        return None
    if epoch in AUDIT_EPOCHS:
        return "round"
    if epoch == epochs_per_task and task_id < task_count - 1:
        return "boundary"
    return None


def promotion_outer_label(epoch: int, kind: str) -> Optional[int]:
    if kind == "boundary":
        return BOUNDARY_OUTER_LABEL
    return ROUND_OUTER_LABEL if epoch >= PROMOTION_START_EPOCH else None


def prune_labels(epoch: int) -> Tuple[int, ...]:
    """Label 3 from the prune start epoch; label 2 as well at the last audit epoch."""
    return ((3,) if epoch >= PRUNE_START_EPOCH else ()) + ((2,) if epoch == max(AUDIT_EPOCHS) else ())


@dataclass(frozen=True)
class Proposal:
    """One functional edit: label inhibition of a column's B/K gates, or a slot prune."""

    family: str            # S-INH | R-INH | F-INH | F-PRUNE
    column: int
    operation: str         # inhibit | prune
    node: Optional[str] = None
    label: Optional[int] = None
    slots: Tuple[int, ...] = ()


@dataclass(frozen=True)
class LeafEdit:
    tree: str              # params | mu | nu
    node: str
    field: str
    key: str
    shape: Tuple[int, ...]
    indices: np.ndarray
    before: np.ndarray
    after: np.ndarray


@dataclass(frozen=True)
class Patch:
    """A proposal's exact sparse edit against the state it was built from."""

    proposal: Proposal
    edits: Tuple[LeafEdit, ...] = field(default_factory=tuple)

    @property
    def content_fingerprint(self) -> str:
        return fingerprint(self.edits)


@dataclass
class _SwapAudit:
    patches: list
    reports: dict
    examples: dict
    harm: dict


def _replace_leaf(tree, node, group, key, value):
    params = tree.nodes[node]
    leaves = {**getattr(params, group), key: jnp.asarray(value)}
    return tree._replace(nodes={**tree.nodes, node: params._replace(**{group: leaves})})


def column_nodes(layout, column: int, *, include_l: bool) -> List[str]:
    """The column's shell nodes in B, K0.., L order (L only when asked)."""
    
    positions = sorted((pos, name) for name, (col, pos) in layout.shells.items() if col == column)
    last = max(pos for pos, _ in positions)
    return [name for pos, name in positions if include_l or pos != last]


def _inhibited(trainer, layout, proposal: Proposal, params):
    
    regions = shell_slices(trainer.cfg)
    roles = trainer.persistent_state.shell_roles
    for name in column_nodes(layout, proposal.column, include_l=False):  # B and every K depth
        weights, log_precision = node_arrays(params.nodes[name])
        after = inhibited_log_precision(weights, log_precision, roles[name], strengths=INHIBITION_STRENGTHS,
                                        dose=INHIBITION_DOSE, floor=INHIBITION_FLOOR)
        for region in REGIONS[1:]:  # kernel gates are never written
            key = "log_precision_" + region
            old = np.asarray(params.nodes[name].biases[key])
            new = after[regions[region]].reshape(old.shape)
            if not np.array_equal(new.view(np.uint32), old.view(np.uint32)):
                params = _replace_leaf(params, name, "biases", key, new)
    return params


def _pruned(trainer, proposal: Proposal, tree, *, moments: bool):
    """Zero the slots' incoming columns, biases and recurrent inputs; gates to the prune value."""
    
    by_region: Dict[str, List[int]] = {}
    for slot in proposal.slots:
        region, index = slot_region(trainer.cfg, int(slot))
        by_region.setdefault(region, []).append(index)
    node = tree.nodes[proposal.node]
    for region, indices in by_region.items():
        idx = np.asarray(indices, dtype=np.int64)
        weights = np.asarray(node.weights[region]).copy()
        weights[..., idx] = 0.0
        tree = _replace_leaf(tree, proposal.node, "weights", region, weights)
        bias = np.asarray(node.biases["b_" + region]).copy()
        bias[..., idx] = 0.0
        tree = _replace_leaf(tree, proposal.node, "biases", "b_" + region, bias)
        gate = np.asarray(node.biases["log_precision_" + region]).copy()
        gate[..., idx] = 0.0 if moments else np.float32(PRUNE_LOG_PRECISION)
        tree = _replace_leaf(tree, proposal.node, "biases", "log_precision_" + region, gate)
        if "recur_" + region in node.weights:  # incoming recurrent columns only
            recurrent = np.asarray(node.weights["recur_" + region]).copy()
            recurrent[:, idx] = 0.0
            tree = _replace_leaf(tree, proposal.node, "weights", "recur_" + region, recurrent)
    return tree


def _swapped(tree, proposal, inner, outer):
    """Swap nonkernel incoming coordinates; reset cross-unit recurrent wiring at the exchanged slots."""
    
    original = tree.nodes[proposal.node]
    (a, i), (b, j) = inner, outer
    for field, prefix in (
        ("weights", ""),
        ("biases", "b_"),
        ("biases", "log_precision_"),
    ):
        x, y = (np.asarray(getattr(original, field)[prefix + r]) for r in (a, b))
        xx, yy = x.copy(), y.copy()
        xx[..., i], yy[..., j] = y[..., j], x[..., i]
        tree = _replace_leaf(tree, proposal.node, field, prefix + a, xx)
        tree = _replace_leaf(tree, proposal.node, field, prefix + b, yy)
    if "recur_" + a in original.weights:
        x, y = (np.asarray(original.weights["recur_" + r]) for r in (a, b))
        xx, yy = x.copy(), y.copy()
        xx[i, :] = 0.0
        xx[:, i] = 0.0
        yy[j, :] = 0.0
        yy[:, j] = 0.0
        xx[i, i], yy[j, j] = y[j, j], x[i, i]
        tree = _replace_leaf(tree, proposal.node, "weights", "recur_" + a, xx)
        tree = _replace_leaf(tree, proposal.node, "weights", "recur_" + b, yy)
    return tree


def _sparse_edits(before: Dict[str, object], after: Dict[str, object], names: Sequence[str]) -> List[LeafEdit]:
    
    edits = []
    for tree in ("params", "mu", "nu"):
        for name in names:
            for group in ("weights", "biases"):
                for key, old in sorted(getattr(before[tree].nodes[name], group).items()):
                    x = np.asarray(old)
                    y = np.asarray(getattr(after[tree].nodes[name], group)[key])
                    indices = np.flatnonzero(x.reshape(-1).view(np.uint32) != y.reshape(-1).view(np.uint32))
                    if indices.size:
                        edits.append(LeafEdit(tree, name, group, key, tuple(x.shape), indices,
                                              x.reshape(-1)[indices].copy(), y.reshape(-1)[indices].copy()))
    return edits


def build_patch(trainer, proposal: Proposal, layout) -> Patch:
    """The proposal's deterministic sparse edit against the trainer's current state."""
    
    adam = adam_state(trainer.opt_state)
    before = {"params": trainer.params, "mu": adam.mu, "nu": adam.nu}
    if proposal.operation == "inhibit":
        after = dict(before, params=_inhibited(trainer, layout, proposal, trainer.params))
        names = column_nodes(layout, proposal.column, include_l=False)
    elif proposal.operation == "swap":
        inner, outer = (slot_region(trainer.cfg, s) for s in proposal.slots)
        after = {k: _swapped(v, proposal, inner, outer) for k, v in before.items()}
        names = [proposal.node]
    elif proposal.operation == "prune":
        after = {tree: _pruned(trainer, proposal, value, moments=tree != "params")
                 for tree, value in before.items()}
        names = [proposal.node]
    return Patch(proposal, tuple(_sparse_edits(before, after, names)))


def apply_patch(trainer, patch: Patch) -> None:
    """Install a patch built from this state: one pointer swap, one params revision, no optimizer step."""
    
    adam = adam_state(trainer.opt_state)
    trees = {"params": trainer.params, "mu": adam.mu, "nu": adam.nu}
    for edit in patch.edits:
        leaf = np.asarray(getattr(trees[edit.tree].nodes[edit.node], edit.field)[edit.key]).copy()
        flat = leaf.reshape(-1)
        flat[edit.indices] = edit.after
        trees[edit.tree] = _replace_leaf(trees[edit.tree], edit.node, edit.field, edit.key, leaf)
    trainer.params = trees["params"]
    trainer.opt_state = with_moments(trainer.opt_state, trees["mu"], trees["nu"])
    trainer.persistent_state.params, trainer.persistent_state.opt_state = trainer.params, trainer.opt_state
    if patch.edits:
        trainer._bump_params_revision()
        if hasattr(trainer, "_last_graph_state"):
            del trainer._last_graph_state  # computed from the replaced parameters


# cumulative old-task harm 


class HarmLedger:
    """Signed net edit-instant losses per old task (never reset), plus training-interval drift."""

    def __init__(self):
        self.net_lost: Dict[int, int] = defaultdict(int)
        self.installs: List[Dict[str, object]] = []
        self.intervals: List[Dict[str, object]] = []
        self._open: Optional[Tuple[str, Dict[int, Dict]]] = None

    def cumulative_passes(self, task_id: int, lost: int, examples: int) -> bool:
        return 100 * (self.net_lost[task_id] + lost) <= HARM_CAP_PERCENT * examples

    def record_install(self, label: str, proposal_id: str, current_task: int, comparator, post, predicted) -> None:
        rows = {}
        for j in range(current_task):
            lost = int(comparator[j]["correct_examples"]) - int(post[j]["correct_examples"])
            self.net_lost[j] += lost
            rows[j] = dict(realized_lost_correct=lost, predicted_lost_correct=int(predicted[j]),
                           cumulative_net_lost_correct=self.net_lost[j], examples=int(post[j]["num_examples"]))
        self.installs.append(dict(round_id=label, proposal_id=proposal_id, current_task=current_task, old_tasks=rows))

    def close_interval(self, label: str, reports: Dict[int, Dict]) -> None:
        """Record training drift since the interval opened, for tasks whose support is unchanged."""
        if self._open is not None:
            start, before = self._open
            for j, report in sorted(reports.items()):
                previous = before.get(j)
                if previous is None or list(previous["support"]) != list(report["support"]):
                    continue
                self.intervals.append(dict(
                    task_id=j, start=start, end=label,
                    correct_delta=int(report["correct_examples"]) - int(previous["correct_examples"]),
                    accuracy_delta_pp=100.0 * (report["accuracy"] - previous["accuracy"]),
                    cross_entropy_delta=report["cross_entropy"] - previous["cross_entropy"],
                ))
        self._open = None

    def open_interval(self, label: str, reports: Dict[int, Dict]) -> None:
        self._open = (label, reports)

    def summary(self) -> Dict[str, object]:
        return dict(cap_percent=HARM_CAP_PERCENT, net_lost_correct=dict(self.net_lost),
                    edit_instant=self.installs, training_intervals=self.intervals)


# the controller 

PROMOTION_FAMILIES = ("S-PROMOTE", "R-PROMOTE")
FUNCTIONAL_FAMILIES = ("S-INH", "R-INH", "F-INH", "F-PRUNE")
_MISSING = object()


class StructuralController:
    """Scheduled audited rounds over the current support; owns dwell, revisions and the harm ledger."""

    def __init__(self, cfg, layout, *, task_count: int, structure: str = "on", promotions: str = "on",
                 shell_edit_mode: str = ROLE_RELABEL):
        self.shell_edit_mode = shell_edit_mode
        self.swap_patches = 0
        self.cfg, self.layout, self.task_count = cfg, layout, int(task_count)
        self.structure = structure
        self.promotions_requested = promotions
        self.promotions = promotions if structure == "on" else "off"
        self.shared = tuple(cfg.column_pool.shared_indices)
        self.ledger = HarmLedger()
        self.dwell = set()                      # (task, node, slot) moved by an installed pair
        self.relabel_pairs = 0
        self.functional_installs = 0
        self.counts = dict(rounds=0, evaluation_passes=0, usage_batches=0, prune_batches=0)
        self.seconds = 0.0
        self.rounds: List[Dict[str, object]] = []
        self.proposals: List[Dict[str, object]] = []
        self.pairs: List[Dict[str, object]] = []
        self.activity = {family: defaultdict(int) for family in PROMOTION_FAMILIES + FUNCTIONAL_FAMILIES}

    def due(self, task_id: int, epoch: int) -> Optional[str]:
        return round_kind(task_id, epoch, epochs_per_task=self.cfg.epochs_per_task, task_count=self.task_count)

    def round(self, trainer, task, epoch: int, *, condition, history, boundary: bool = False):
        return self._round(trainer, task, int(epoch), condition, history, bool(boundary))

    def observe_boundary(self, task_id: int, reports) -> None:
        """Close and reopen the training interval at a task boundary (reporting only)."""
        self.ledger.close_interval(f"boundary_{task_id}", reports)
        self.ledger.open_interval(f"boundary_{task_id}", reports)

    def summary(self) -> Dict[str, object]:
        return dict(
            switches=dict(structure=self.structure, promotions=self.promotions,
                          promotions_requested=self.promotions_requested),
            schedule=dict(audit_epochs=list(AUDIT_EPOCHS), promotion_start_epoch=PROMOTION_START_EPOCH,
                          prune_start_epoch=PRUNE_START_EPOCH, task_count=self.task_count,
                          boundary_tasks=[t for t in range(1, self.task_count - 1)]),
            totals=dict(relabel_pairs=self.relabel_pairs, functional_installs=self.functional_installs,
                        seconds=self.seconds, **self.counts,
                        **({"swap_patches": self.swap_patches} if self.shell_edit_mode == SLOT_SWAP else {})),
            # `activity` counts rounds per family and status; `relabel_pairs` counts individual label exchanges.
            counting=dict(activity="rounds per family and status", relabel_pairs="individual label exchanges",
                          functional_installs="installed patches (at most one per round)"),
            activity={family: dict(statuses) for family, statuses in self.activity.items()},
            rounds=self.rounds, proposals=self.proposals, promotions=self.pairs, harm=self.ledger.summary(),
        )

    # one round

    def _round(self, trainer, task, epoch, condition, history, boundary):
        
        started, tid = time.perf_counter(), task.task_id
        rid = f"task_{tid}_epoch_{epoch}" + ("_boundary" if boundary else "")
        state = trainer.persistent_state
        installs_before, relabels_before = self.functional_installs, self.relabel_pairs
        reused = condition.column if condition.kind == "reuse" else None
        fresh = tuple(condition.writable)
        supports = {j: tuple(history[j]) for j in range(tid + 1)}
        record = dict(round_id=rid, task_id=tid, epoch=epoch, boundary=boundary, global_step=state.global_step,
                      support=list(condition.support))
        statuses = {}

        comparator, arrays = self._audit(trainer, tid, supports)
        self.ledger.close_interval(f"{rid}:comparator", comparator)
        record["comparator_J"] = self._objective(comparator, tid)
        usage, nodes = self._usage(trainer, tid, epoch, reused, history, supports)
        outer = promotion_outer_label(epoch, "boundary" if boundary else "round")
        latest = comparator
        
        if outer is None:
            statuses.update({family: "not_due" for family in PROMOTION_FAMILIES})
        else:
            latest, arrays = self._promote(trainer, tid, rid, outer, usage, nodes, reused, supports, comparator, arrays,
                                           record, statuses)
        if self.structure != "on":
            statuses.update({family: "switched_off" for family in FUNCTIONAL_FAMILIES})
        elif boundary:
            statuses.update({family: "not_due" for family in FUNCTIONAL_FAMILIES})
        else:
            latest = self._functional(trainer, task, epoch, rid, reused, fresh, supports, latest, arrays,
                                      record, statuses) or latest
        self.ledger.open_interval(f"{rid}:end", latest)
        installs, relabels = self.functional_installs - installs_before, self.relabel_pairs - relabels_before
        
        for family, status in statuses.items():
            self.activity[family][status] += 1
        
        seconds = time.perf_counter() - started
        self.seconds += seconds
        self.counts["rounds"] += 1
        record.update(status="complete", relabels_installed=relabels, functional_installed=installs,
                      activity=statuses, seconds=seconds)
        self.rounds.append(record)
        
        log_progress(f"structural round {rid} comparator_J={record['comparator_J']:.6f} relabels={relabels} "
                     f"functional={installs} activity={statuses}", component="structure")
        return record

    def _audit(self, trainer, tid, supports):
        """All seen validation tasks (certificates fixed, RNG restored), tagged with their support."""
        
        reports, examples = collect_validation(trainer, range(tid + 1), {tid: supports[tid]})
        for j, report in reports.items():
            report["support"] = list(supports[j])
        self.counts["evaluation_passes"] += tid + 1
        return reports, examples

    @staticmethod
    def _objective(reports, tid) -> float:
        return float(teacher_objective({j: r["cross_entropy_float64"] for j, r in reports.items()}, tid)[0])

    def _activations(self, trainer, task, loader, support, names, seed):
        """Shell `z_mu` on one seeded batch of a loader copy; the parent stream and RNG never move."""
       
        batch = next(iter(dataclasses.replace(loader, shuffle=True, seed=int(seed), max_batches=1)))
        with preserve_reporting_state(trainer):
            clamps = trainer._build_clamps(batch, task, tuple(sorted(support)), refresh_certificates=False,
                                           include_targets=False)
            state = trainer._run_evaluation_inference(trainer.params, clamps, jax.random.PRNGKey(int(seed) % 2 ** 31))
            return jax.device_get({name: state.nodes[name].z_mu for name in names})

    def _usage(self, trainer, tid, epoch, reused, history, supports):
        """Unit usage of shared columns in every seen task and of the reused column in its contexts."""
        
        contexts = {column: list(range(tid + 1)) for column in self.shared}
        if reused is not None:
            dependents = [j for j, support in sorted(history.items()) if j < tid and reused in support]
            contexts[reused] = sorted({*dependents, tid})
        by_task = defaultdict(list)
        
        for column, tasks in contexts.items():
            for j in tasks:
                by_task[j].append(column)
        
        usage = defaultdict(dict)
        for j in sorted(by_task):
            names = [n for column in by_task[j] for n in column_nodes(self.layout, column, include_l=True)]
            seed = round_seed(self.cfg.seed, j, tid, epoch, USAGE_TAG)
            task = trainer.tasks[j]
            values = self._activations(trainer, task, task.validation_loader, supports[j], names, seed)
            for name in names:
                usage[name][j] = unit_usage(values[name])
            self.counts["usage_batches"] += 1
        
        nodes = [n for column in sorted(contexts) for n in column_nodes(self.layout, column, include_l=True)]
        return usage, nodes

    # promotion/demotion 

    def _promote(self, trainer, tid, rid, outer, usage, nodes, reused, supports, comparator, arrays, record,
                 statuses):
        
        state = trainer.persistent_state
        frozen = {(n, s) for (t, n, s) in self.dwell if t == tid}
        pairs = evidence_pairs(state.shell_roles, usage, nodes, outer, min_contexts=PROMOTION_MIN_CONTEXTS,
                               frozen=frozen)
        
        for pair in pairs:
            pair["column"] = self.layout.shells[pair["node"]][0]
            pair["family"] = "S-PROMOTE" if pair["column"] in self.shared else "R-PROMOTE"
        record.update(promotion_outer_label=outer, promotion_pairs=len(pairs), promotions_installed=0)
        install = self.promotions == "on" and bool(pairs)
        
        for family in PROMOTION_FAMILIES:
            hit = any(pair["family"] == family for pair in pairs)
            statuses[family] = ("switched_off" if self.promotions != "on" else "installed" if hit
                                else "no_proposal")
        
        if not install:
            self.pairs.extend(dict(pair, round_id=rid, task_id=tid, status="shadow") for pair in pairs)
            return comparator, arrays

        if self.shell_edit_mode == SLOT_SWAP:
            return self._swap_promotions(trainer, tid, rid, pairs, supports, comparator, arrays, record, statuses)

        before = (state.shell_roles, state.roles_revision, trainer.write_policy)
        roles = state.shell_roles
        
        for pair in pairs:
            roles = relabel(roles, pair["node"], pair["promoted_slot"], pair["demoted_slot"])
        scaled = self.shared + (() if reused is None else (reused,))
        table = unit_scale_table(trainer.structure, self.cfg, roles, scaled)
        
        try:
            state.shell_roles = roles
            state.roles_revision += len(pairs)
            trainer.set_write_policy(dataclasses.replace(trainer.write_policy, unit_scales=table))
            post, post_arrays = self._audit(trainer, tid, supports)
        
        except BaseException:
            state.shell_roles, state.roles_revision = before[0], before[1]
            trainer.set_write_policy(before[2])
            raise
        # A relabel changes no parameter; record whether the audited function stayed bitwise the same.
        bitwise_equal = all(
            np.asarray(post_arrays[j][key]).dtype == np.asarray(arrays[j][key]).dtype
            and np.asarray(post_arrays[j][key]).tobytes() == np.asarray(arrays[j][key]).tobytes()
            for j in range(tid + 1) for key in ("prediction", "cross_entropy"))
        
        self.relabel_pairs += len(pairs)
        for pair in pairs:  # dwell only for installed pairs
            self.dwell.update({(tid, pair["node"], pair["promoted_slot"]), (tid, pair["node"], pair["demoted_slot"])})
            self.pairs.append(dict(pair, round_id=rid, task_id=tid, status="installed"))
        self.ledger.record_install(rid, "relabel", tid, comparator, post, {j: 0 for j in range(tid)})
        record.update(promotions_installed=len(pairs), relabel_function_bitwise_equal=bitwise_equal)
        return post, post_arrays

    def _swap_promotions(self, trainer, tid, rid, pairs, supports, comparator, arrays, record, statuses):
        """Audit the joint physical exchange, then per-column alternatives if it exceeds the harm cap."""
        def audit(group):
            clone = trainer.isolated_clone()
            moves = []
            for pair in group:
                proposal = Proposal(pair["family"], pair["column"], "swap", pair["node"], pair["outer_label"],
                                    (pair["demoted_slot"], pair["promoted_slot"]))
                patch = build_patch(clone, proposal, self.layout)
                if patch.edits:
                    apply_patch(clone, patch)
                    moves.append((pair, patch))
            reports, examples = self._audit(clone, tid, supports)
            harm = self._harm(reports, comparator, tid)
            return _SwapAudit(moves, reports, examples, harm)

        chosen = audit(pairs)
        if not chosen.harm["passes"]:
            passing = []
            for column in sorted({p["column"] for p in pairs}):
                subset = audit([p for p in pairs if p["column"] == column])
                if subset.patches and subset.harm["passes"]:
                    passing.append(subset)
            chosen = None
            if len(passing) > 1:
                union = audit([pair for subset in passing for pair, _ in subset.patches])
                if union.harm["passes"]:
                    chosen = union
            if chosen is None and passing:
                # Subsets are already in column order, which breaks objective ties.
                chosen = min(passing, key=lambda subset: self._objective(subset.reports, tid))

        installed = set()
        if chosen and chosen.patches:
            moves = chosen.patches
            post, arrays = self._install_patches(trainer, tid, [patch for _, patch in moves], supports)
            self.ledger.record_install(rid, "slot_swap", tid, comparator, post,
                                       {j: row["lost_correct"] for j, row in chosen.harm["per_task"].items()})
            self.swap_patches += len(moves)
            comparator = post
            for pair, _ in moves:
                self.dwell.update((tid, pair["node"], pair[k]) for k in ("promoted_slot", "demoted_slot"))
                installed.add(pair["node"])
        for pair in pairs:
            self.pairs.append(dict(pair, round_id=rid, task_id=tid,
                                   status="installed" if pair["node"] in installed else "not_installed"))
        for family in PROMOTION_FAMILIES:
            members = [p for p in pairs if p["family"] == family]
            if members and not any(p["node"] in installed for p in members):
                statuses[family] = "not_installed"
        record["promotions_installed"] = len(installed)
        return comparator, arrays

    # audited functional edits 

    def _proposals(self, trainer, task, epoch, reused, fresh, supports):
        rows = [Proposal("S-INH", c, "inhibit") for c in self.shared]
        if reused is not None:
            rows.append(Proposal("R-INH", reused, "inhibit"))
        rows += [Proposal("F-INH", c, "inhibit") for c in fresh]
        labels, silent = prune_labels(epoch), 0
        if labels and fresh:
            # One augmented current-task fit batch, shared by every fresh column; old fit data is never read.
            names = [n for c in fresh for n in column_nodes(self.layout, c, include_l=True)]
            seed = round_seed(self.cfg.seed, task.task_id, epoch, PRUNE_PROBE_TAG)
            values = self._activations(trainer, task, task.train_loader, supports[task.task_id], names, seed)
            self.counts["prune_batches"] += 1
            usage = {name: unit_usage(values[name]) for name in names}
            for c in fresh:
                named = [(n, trainer.params.nodes[n]) for n in column_nodes(self.layout, c, include_l=True)]
                for label in labels:
                    hit = prune_trigger(named, trainer.persistent_state.shell_roles, usage, label,
                                        weak_fraction=PRUNE_WEAK_FRACTION, score_quantile=PRUNE_SCORE_QUANTILE)
                    if hit is None:
                        silent += 1
                    else:
                        rows.append(Proposal("F-PRUNE", c, "prune", node=hit["node"], label=label,
                                             slots=hit["slots"]))
        return [(f"{p.family}_{i:02d}", p) for i, p in enumerate(rows)], silent

    def _harm(self, reports, comparator, tid):
        counts = {j: comparator[j]["num_examples"] for j in range(tid)}
        harm = harm_check({j: reports[j]["correct_examples"] for j in range(tid)},
                          {j: comparator[j]["correct_examples"] for j in range(tid)}, counts)
        for j, row in harm["per_task"].items():
            row["per_edit_passes"] = row["passes"]
            row["cumulative_passes"] = self.ledger.cumulative_passes(j, row["lost_correct"], row["examples"])
            row["passes"] = row["per_edit_passes"] and row["cumulative_passes"]
        harm["passes"] = all(row["passes"] for row in harm["per_task"].values())
        return harm

    def _functional(self, trainer, task, epoch, rid, reused, fresh, supports, comparator, arrays, record, statuses):
        
        tid = task.task_id
        proposals, silent = self._proposals(trainer, task, epoch, reused, fresh, supports)
        rows, reports, examples, patches, learned, seen = {}, {}, {"no_edit": arrays}, {}, {}, {}
        for pid, proposal in proposals:
            patch = build_patch(trainer, proposal, self.layout)  # every proposal is built from the unchanged parent
            row = dict(round_id=rid, proposal_id=pid, family=proposal.family, column=proposal.column,
                       operation=proposal.operation, node=proposal.node, label=proposal.label,
                       slots=list(proposal.slots), coordinates=int(sum(e.indices.size for e in patch.edits)),
                       selected=False)
            rows[pid] = row
            if not patch.edits:
                row["status"] = "noop"
                continue
            fp = patch.content_fingerprint
            if fp in seen:
                row.update(status="alias", alias_of=seen[fp])
                continue
            seen[fp] = pid
            clone = trainer.isolated_clone()  # zero optimizer updates; never a previous candidate's state
            apply_patch(clone, patch)
            reports[pid], examples[pid] = self._audit(clone, tid, supports)
            del clone
            patches[pid], learned[pid] = patch, proposal.column
            row.update(status="audited", J=self._objective(reports[pid], tid))
        record.update(functional_proposals=len(proposals), functional_audited=len(learned), prune_silent=silent)

        winner = None
        if learned:
            bound = score_family(examples, tid, tuple(learned), round_seed(self.cfg.seed, tid, epoch, BOOTSTRAP_TAG),
                                 comparator_id="no_edit")
            harm = {pid: self._harm(reports[pid], comparator, tid) for pid in learned}
            winner, reasons = decide(learned, bound, harm)
            record.update(margin=bound["margin"], quantile=bound["quantile"])

            for pid in learned:
                rows[pid].update(gain=bound["gain"][pid], lower_bound=bound["lower_bound"][pid],
                                 harm={j: dict(lost=r["lost_correct"], per_edit=r["per_edit_passes"],
                                               cumulative=r["cumulative_passes"])
                                       for j, r in harm[pid]["per_task"].items()},
                                 qualifies=not reasons[pid], reasons=reasons[pid])
                
        for family in FUNCTIONAL_FAMILIES:
            mine = [row for row in rows.values() if row["family"] == family]
            statuses[family] = (
                "not_due" if family == "F-PRUNE" and not prune_labels(epoch)
                else "no_proposal" if not mine
                else "installed" if winner is not None and rows[winner]["family"] == family
                else "noop_or_alias" if all(row["status"] in ("noop", "alias") for row in mine)
                else "qualified_not_selected" if any(row.get("qualifies") for row in mine)  # outranked
                else "failed_acceptance"
            )

        post = None
        if winner is not None:
            post = self._install(trainer, tid, rid, winner, patches[winner], supports)
            rows[winner]["selected"] = True
            self.ledger.record_install(rid, winner, tid, comparator, post,
                                       {j: harm[winner]["per_task"][j]["lost_correct"] for j in range(tid)})
            record["functional_selected"] = winner

        self.proposals.extend(rows.values())
        return post

    def _install(self, trainer, tid, rid, pid, patch, supports):
        post, _ = self._install_patches(trainer, tid, [patch], supports)
        self.functional_installs += 1
        log_progress(f"structural install {rid} {pid} coordinates={sum(e.indices.size for e in patch.edits)}",
                     component="structure")
        return post

    def _install_patches(self, trainer, tid, patches, supports):
        """Install audited patches, then audit the installed state: its reports are the next comparator."""

        state = trainer.persistent_state
        saved = (trainer.params, trainer.opt_state, state.params_revision,
                 getattr(trainer, "_last_graph_state", _MISSING))
        try:
            for patch in patches:
                apply_patch(trainer, patch)
            return self._audit(trainer, tid, supports)
        except BaseException:
            trainer.params, trainer.opt_state, state.params_revision = saved[0], saved[1], saved[2]
            state.params, state.opt_state = trainer.params, trainer.opt_state
            if saved[3] is _MISSING:
                if hasattr(trainer, "_last_graph_state"):
                    del trainer._last_graph_state
            else:
                trainer._last_graph_state = saved[3]
            raise
