# HiBaCaML: Algorithm

This document explains how the ideas of the HiBaCaML/ColBa papers are realized in
this codebase: what each mechanism computes, where it lives, and where the code
deviates from the papers. The original HiBaCaML paper is
[*Hierarchical Bayesian Causal Modular Learning: A Two-Level Columnar Architecture for Continual Learning*](https://link.springer.com/chapter/10.1007/978-3-032-33010-9_21).
Companion documents:

- [CODE_STRUCTURE.md](CODE_STRUCTURE.md): every module and how a run flows through them.
- [EXPERIMENTS.md](EXPERIMENTS.md): the experiment runners, their configurations,
  how to run them, and reference results.
- [COLUMN_REUSE_AND_SHELL_ADAPTATION.md](COLUMN_REUSE_AND_SHELL_ADAPTATION.md): the
  support and shell controllers used by the Split-CIFAR-10 runner.

Notation: `T0, T1, ...` are the tasks of a continual-learning sequence in order; a
*support* is the set of columns active for a task; *shared* columns are always active.

## 1. Overview

The codebase implements this as a FabricPC/JAX graph with:

- a fixed pool of column modules, configured by `ColumnPoolConfig` (20 columns in
  the MNIST configuration, 40 in the CIFAR one);
- a support mask that activates the shared columns plus a few selected nonshared
  columns (2 + 3 for Split-MNIST, 3 + 4 for Split-CIFAR-10);
- shell-bank column internals with kernel, tier1, tier2, and tier3 channels;
- a certificate and shell-controller subsystem that summarizes and edits column
  internals;
- for Split-MNIST, a training teacher that searches support candidates, scores
  short rollouts over shell-controller settings (`phi`), and performs one-swap
  maintenance. At inference the default Class-IL runner routes each image to a
  saved support and predicts a digit with a single ten-way head.
- for CIFAR-10, a convolutional stem in front of the columns; Split-CIFAR-10 adds
  two audited controllers: restricted column reuse at task boundaries and shell adaptation
  during training (section 3);
- four base experiment runners: Split-MNIST, Full-MNIST, Full-CIFAR-10 and
  Split-CIFAR-10.

The backprop Class-IL benchmark fixes the first nonshared tuple at (2, 3, 4).
At searched boundaries Split-MNIST enumerates adaptive-only supports and can
admit additional candidates through reserve recruitment. Precision-like parameters and
certificates summarize internal state. All runners default to
backpropagation. Both MNIST runners also support predictive coding.
The training teacher and image-only inference router have
separate banks and decision rules. [Support router guide](SUPPORT_ROUTER.md)


## 2. Paper Concepts to Implementation

### 2.1 HiBaCaML Tuple: `H = (N, C, delta, pi, T)`

**Paper purpose.** The paper defines HiBaCaML as a family of structurally
restricted component learners `N`, a combiner `C`, internal probabilistic states
`delta`, a top-level controller `pi`, and local counterfactual teachers `T`.
Sparse supports and certificates implement two of the paper's proposed mechanisms.
Several components, including the composer and shared columns, still receive writes
from multiple tasks. The implementation alone does not establish the paper's
cross-coupling bounds or a retention benefit from certificates.

**Implementation location.**

- `hibacaml/graph/builder.py:create_hibacaml_structure`
- `hibacaml/types.py:PersistentHiBaCaMLState`
- `hibacaml/training/trainer.py:HiBaCaMLTrainer` (abstract base)
- `hibacaml/training/pc.py:HiBaCaMLPCTrainer`
- `hibacaml/training/backprop.py:HiBaCaMLBackpropTrainer`
- `hibacaml/control/search.py:ExactSearchService`
- `hibacaml/control/certificates.py:CertificateController`
- `hibacaml/control/shells.py:ShellController`
- `hibacaml/control/router.py:Router`

**Implementation details.**

- `N`: each column is a FabricPC subgraph created inside
  `create_hibacaml_structure`. Column metadata records nodes such as
  `b_micro`, `k_micro`, `l_micro`, `feature_pool`, gates, logits, and
  certificate inputs.
- `C`: the combiner pools the active columns' logits and adds a correction from
  the attention-style column composer. `ScaledAddNode` combines `pooled_logits`
  with the `ColumnComposerNode` correction and applies softmax.
- `delta`: persistent internal state is represented by `ShellStats`,
  `ColumnCertificate`, precision-like shell biases, support snapshots, and
  controller audit tables in `PersistentHiBaCaMLState`.
- During Split-MNIST training, `ExactSearchService` implements teacher-first support control (`pi`). It
  performs boundary search, support posterior ranking, phi rollout search,
  replay-bank reselection, and local one-swap maintenance.
- `T`: local teachers are implemented as support one-swap audits and demotion
  swap audits in `ExactSearchService.local_one_swap` and
  `ExactSearchService.demotion_swap_audit`.

In the Split-CIFAR-10 runner, `pi` and `T` are instead realized by
`hibacaml/control/reuse.py:BoundarySelector` (restricted column reuse) and
`hibacaml/control/structure.py:StructuralController` (audited shell adaptation);
see section 3.

**Inference support.** The Split-MNIST Class-IL runner fits one entry in a
separate prototype bank after the teacher freezes each task's support. At
the default settings it fits 20 Euclidean k-means centroids on deskewed fit
images and scores new images using bounded extended tangent distance. A
shift/rotation tangent profile on ordinary normalized pixels is also available.
The classifier
receives the original normalized image, the selected support plus shared columns,
masked certificates and a zero composer query. The predicted digit is the
argmax across all ten outputs. Split-CIFAR-10 evaluates each task under its
saved support.

### 2.2 Structurally Restricted Component Learners / Columns

**Paper purpose.** ColBa columns are not arbitrary dense experts. They are
restricted modules intended to align with recurring causal mechanisms. The
paper's Split-MNIST configuration describes 20 columns: 2 shared, 15 adaptive,
and 3 reserve columns, with 5 active columns per example.

**Implementation location.**

- `hibacaml/config/defaults.py:ColumnPoolConfig`
- `hibacaml/graph/builder.py:create_hibacaml_structure`
- `hibacaml/control/support.py`

**Implementation details.**

`ColumnPoolConfig` defines:

- `total_columns = 20`
- `shared_count = 2`
- `adaptive_count = 15`
- `reserve_count = 3`
- `topk_nonshared = 3`
- `active_support_size = shared_count + topk_nonshared`

The graph builder loops over `range(total_columns)` and creates a namespace
`col{index}` for each column. Shared columns are not structurally separate in
the graph; they are made always-active by support construction:

```text
support_mask_from_nonshared(cfg, nonshared)
  -> build_full_support(cfg, nonshared)     # sorted shared and nonshared indices
  -> _support_mask(pool, full_support)      # cached vector with ones at those indices
  -> ElementwiseGateNode gates per column
```

**Alignment status.** Mostly exact. The 20-column partition and 5-active-column
runtime semantics match the paper. A notable deviation is candidate enumeration:
the paper describes searching all `18 choose 3 = 816` nonshared sets from
adaptive plus reserve columns, while the code's ordinary enumeration uses only
adaptive columns (`15 choose 3 = 455`) in `enumerate_nonshared_supports`.
Reserve candidates are introduced conditionally through
`enumerate_reserve_recruitment_supports` when saturation/posterior diagnostics
trigger recruitment.

The CIFAR configuration (`make_hibacaml_config("cifar")`) uses 40 columns. Each
CIFAR runner sets its own partition: Full-CIFAR-10 uses 4 shared + 5 adaptive
columns active and 31 inactive reserve columns. Split-CIFAR-10 uses 3 shared + 31 adaptive + 6 reserve with
4 nonshared columns active per task.

### 2.3 Micro-Columns and Shell Semantics

**Paper purpose.** The paper describes three typed micro-columns `K`, `L`, and
`B`: kernel center, lateral refinement, and bridge. Each carries a hard kernel
plus concentric shells. Inner structure is reusable, middle structure is
semi-general, and outer structure is task-local residue. Pruning is outside-in,
promotion consolidates useful motifs inward, and demotion/recycling moves stale
or too-specific structure outward.

**Implementation location.**

- `hibacaml/nodes/micro_columns.py`
- `hibacaml/graph/builder.py:create_hibacaml_structure`
- `hibacaml/control/shells.py:ShellController`

**Implementation details.**

The code maps the paper's `B/K/L` roles to three node families:

- `ShellBankInputNode` as `b_micro`, fed by gated patch tokens.
- `ShellBankRecurrentNode` as one or more `k_micro` depth nodes, with recurrent
  self-dynamics across settling steps.
- `ShellBankResidualNode` as `l_micro`, receiving skip inputs from its own
  column's `b_micro` and `k_micro` nodes, and lateral inputs from the last
  `k_micro` depth node of the other columns.

In feedforward backprop evaluation, a column outside the supplied support
receives zero input tokens. Its last K node can still send an image-independent
offset through these lateral edges. A parameter change in that column can
therefore alter another task’s output even when the two supports are disjoint.

Each shell-bank node stores separate weights/biases for `kernel`, `tier1`,
`tier2`, and `tier3`. The dimensions come from:

- `memory_dim = 8` for `kernel`;
- `shell_sizes = (4, 6, 8)` for tiers 1, 2, and 3;
- `kernel_depth = 2` by default, so the graph has two kernel recurrent nodes
  per column even though the conceptual paper summary says three typed
  micro-columns.

The CIFAR configuration uses `memory_dim = 32`, `shell_sizes = (10, 20, 30)` and
`kernel_depth = 3`, i.e. 92 units per shell node. The kernel units of shared columns' `k_micro`
nodes can optionally read only the kernel coordinates of their inputs
(`shared_k_connectivity = "kernel-only"`, used by Split-CIFAR-10).

**Role labels (Split-CIFAR-10).** `hibacaml/control/roles.py` gives every shell unit a tier
*label* (0 kernel, 1-3 shells) separate from its physical storage slot. Labels
start equal to the physical layout; kernel units always keep label 0 and each node
keeps its physical tier sizes. Labels decide per-unit write rates and certificate
tier statistics, and relabelling two units never moves a parameter or optimizer
moment. The default shell editor exchanges labels. The selectable physical
editor exchanges nonkernel slots and their moments under a validation harm
audit (section 3).

During Split-MNIST training, `ShellController.apply_structural_edits` performs
the following operations.

- same-tier inhibition by reducing `log_precision_*` values for redundant
  units;
- outside-in pruning for tier3 and tier2 when occupancy exceeds semantic
  targets;
- promotion-like swaps from outer to inner shells when outer score exceeds
  inner score by `replacement_margin_base`;
- demotion is not applied directly in this routine; it goes through the audited
  `demotion_swap_audit` path.

Structural observations are reduced by an un-jitted JAX projection and copied
to the host in one grouped transfer before the ordered comparisons. Demotion candidates use a separate projection because their audit
observes the parameter tree after structural edits. Prune and swap mutations
use mask-wise selection while preserving the selected units and parameter
values exactly.

`ShellController` runs only when `enable_structural_edits` is on (the Split-MNIST
configuration). The CIFAR runners turn it off; Split-CIFAR-10 uses the audited shell
adaptation of section 3 instead.

**Split-MNIST shell modes.** In the default `slot_swap` mode a swap exchanges
incoming weight columns, biases and log precisions. Recurrent weights and Adam
moments keep their physical coordinates. In `role_relabel` mode a swap changes
tier membership, which guides subsequent shell decisions and certificate
aggregation. Inhibition and pruning still write real parameters. In both modes
MNIST kernels remain trainable and can exchange roles with tier 1, through a
per-update promotion or an audited demotion. Pruning targets tiers 2 and 3.
Inhibition targets tiers 1–3.

### 2.4 Internal Probabilistic State and Certificates

**Paper purpose.** The paper argues that internal state should flow upward into
selection. Certificates summarize reusable shared mass, specificity load,
demotion pressure, saturation, and similarity signatures. The theorem on
certificates concerns Bayes-optimal estimation of reuse utility under squared
loss. The implementation uses a fixed formula to score candidates, so its
behavior does not test that estimator or establish the value of the certificate
signal.

**Implementation location.**

- `hibacaml/types.py:ColumnCertificate`
- `hibacaml/types.py:ShellStats`
- `hibacaml/control/certificates.py:CertificateController.refresh_certificates`
- `hibacaml/control/certificates.py:CertificateController.certificate_matrix`
- `hibacaml/control/scoring.py:SupportScorer._certificate_reuse_score`

**Implementation details.**

`CertificateController.refresh_certificates` owns observation and certificate
production. Its un-jitted JAX projection reduces graph parameters and `z_mu`
to six compact column/node/shell arrays. One grouped `jax.device_get` transfers
those arrays, after which shell EMAs and certificate fields are aggregated in
Python with float64 arithmetic. Certificate fields include:

- `q_mean`, derived from sigmoid shell precisions;
- `prec_mean`, derived from exponentiated shell precision parameters;
- `pred_mean`, from mean predicted activation magnitude;
- `live_frac`, the kernel shell's occupancy only — not the all-shell mean;
- `tier_q` and `tier_occ`, the per-tier precision and occupancy means;
- `shared_abstraction_mass`;
- `specificity_load`;
- `demotion_pressure`;
- `saturation`, the mean occupancy across all shells (kernel plus all tiers),
  which is the all-shell figure `live_frac` is easily mistaken for;
- `similarity_signature`, computed as cosine similarity between certificate
  vectors.

Similarity uses a vectorized float32 host calculation and is retained in
serialized state, fingerprints and exports. The teacher and composer use
other fields for their decisions. Similarity uses 14 scalar components,
while the composer gathers a 10-field subset. That composer stack
is cached by persistent-state identity and `certificates_revision`; refreshing
certificates increments the revision once and invalidates the stack, while a
parameter revision alone does not.

`certificate_matrix` masks the cached stack by active support, and
`certificate_stack_for_masks` masks it for a stack of supports at once. Certificates
refresh every `cert_refresh_interval` training updates. Split-MNIST also refreshes
them after every update's structural edits and in its controller audits, and the
predictive-coding learner refreshes them on every training batch while building
its clamps. Reporting evaluations never refresh certificates.

With role labels installed, tier statistics aggregate the units carrying each
label. Split-CIFAR-10 holds certificates fixed while validating a relabel and
observes the new memberships at the next refresh. Split-MNIST's logical shell
editor refreshes certificates after applying per-update edits and after an
accepted role demotion.

The static support scoring path also uses `_certificate_reuse_score`, which
rewards `q_mean` and
`shared_abstraction_mass` while penalizing specificity, demotion pressure, and
saturation. In `default` mode, `certificate_support_weight` is set to
`0.05`.

**Alignment status.** Faithful as a compact certificate channel. The
implementation does not maintain a full Bayesian posterior over internal
motifs; it uses precision-like parameters, EMAs, occupancy metrics, and
certificate summaries as a practical proxy.

### 2.5 Top-Level Controller and Teacher-First Search

This controller is used by the Split-MNIST runner. The CIFAR runners turn it off
(`enable_exact_search = False`); Split-CIFAR-10 uses restricted column reuse
instead (section 3).

**Paper purpose.** The teacher-first regime uses exact combinatorial search at
task boundaries, a multi-objective criterion coupling current-task fit with
old-task retention, a support-switching penalty, local one-swap audits during a
task, and short rollouts to choose low-dimensional shell-controller settings.

**Implementation location.**

- `hibacaml/control/search.py:ExactSearchService`
- `hibacaml/control/support.py`
- `hibacaml/config/defaults.py:ExactSearchConfig`
- `hibacaml/types.py:BoundaryBundle`, `SupportSearchRow`,
  `ControllerSearchRow`, `LocalSwapRow`, `DemotionSwapAuditRow`

**Implementation details.**

Boundary search follows this control flow:

```text
train_task(task)
  -> boundary_search(task_id) if no support is already set
     -> make_bundle(task_id)
        -> current task eval batches       (validation split)
        -> rollout train batches           (fit split)
        -> worst-old eval batch            (validation split)
        -> mixed-old fragments             (validation split)
     -> enumerate_nonshared_supports(cfg) and phi_candidates()
     -> SupportScorer.static_rows(...)
     -> support posterior ranking
     -> optional reserve recruitment
     -> shortlist top support candidates
     -> rollout_rows(...) per shortlist entry, one trajectory per phi class
     -> replay-bank reselection
     -> set_boundary_choice(...)
  -> set_current_support(...)
```

The boundary objective is:

```text
current_first_loss
+ current_remaining_loss
+ exact_old_worst_weight * old_worst_loss
+ exact_old_mix_weight * old_mix_loss
+ switch_penalty
```

The teacher chooses the worst old task by validation accuracy, then scores its
validation prefix and a mixed prefix from the old tasks under their own saved
supports. It reuses each old task's first ordered validation batch to assemble
the mixed fragments. The MNIST teacher uses the composite evaluation loss.
The CIFAR reuse teacher in section 3 uses final-output class cross-entropy.
On a fixed parent model these old-task terms are common
to every static support candidate. Training a rollout clone can change the old
losses, so old-task retention can distinguish candidates at that stage. Final
boundary reselection evaluates the original rollout winner, its neighbors and
bank proposals on the parent again.

`rollout_rows` scores every phi candidate at one support. A trajectory clones
the trainer, trains over the rollout batches, applies the same gradient masking
and shell edits as training, and re-evaluates the boundary objective. The phi
neighborhood is deterministic: the current four-value `PhiConfig` plus bounded
+/- perturbations of each coordinate.

Two exact reductions shrink the physical work while keeping the logical grid.
Phi reaches a trajectory only through `apply_structural_edits`, which reads
`outer_quantile`, `middle_quantile`, and `replacement_margin_base`;
`demotion_min_role_gain` is read only by `demotion_swap_candidates`, which no
rollout runs. Candidates sharing `rollout_trajectory_key` therefore drive one
trajectory, and `_controller_row` rebuilds each logical row from it with that
row's own penalty. Separately, `training_update` takes no phi at all, so a
support's first update runs once on a prefix clone and every trajectory resumes
from it. With eight shortlisted supports, nine distinct phi settings and four
rollout batches, this turns 72 logical rows into 56 trajectories and 288
update invocations into 176, leaving all 72 rows, their
encounter order, and strict-`<` winner selection unchanged. `boundary_search`
records both the logical and the physical counts in `timing_summaries`.

`resume_clone` exists because `clone()` deliberately drops `_last_graph_state`.
A trial resuming from its own preceding update must keep it: predictive coding
refreshes certificates while the next clamp set is built, and without that
observation the refresh would run against a zero placeholder and move
decision-bearing certificate fields.

The old-task audit terms (`old_worst_loss`, `old_mix_loss`) are memoized in
`SupportScorer._old_audit_cache`, keyed by trainer identity, bundle identity,
`params_revision`, and `certificates_revision`. Trainer identity must come from
`HiBaCaMLTrainer.instance_id`, a monotonic counter, and **not** from `id(trainer)`:
every rollout clone reaches the same revisions and is released as soon as its
trajectory ends, so CPython reuses the address and distinct candidates would
collide on one cache entry and silently share each other's old-task losses.
`make_bundle` clears the cache, so an entry never outlives the bundle it was
keyed on, and a rollout or demotion trial declines to store at all: its entry
keys on an instance id the parent never uses, so it could only ever be written
and never read.

This audit cache is intentionally distinct from ordinary evaluation. General
loader evaluation is not cached, because certificates, loader position, RNG and
other state can affect its result. Every evaluation request therefore executes,
advances its normal RNG transition, and performs a requested certificate refresh. Both revision
counters remain because the audit cache depends on parameters and
the current certificate inputs.

During training, when exact search is enabled, `HiBaCaMLTrainer.train_task` runs
`local_one_swap` every `maintenance_interval` steps for tasks after task 0. It also
runs `demotion_swap_audit` at a configured interval when that audit is enabled.

**Alignment status.** Strong match for teacher-first control and local
counterfactual teachers. The replay-bank reselection layer is an implementation
extension beyond the core paper narrative: it stores prior accepted supports and
can propose similar support candidates using a file-backed `SelectorBank`.

### 2.6 Local One-Swap Monotonicity

**Paper purpose.** An exact one-swap teacher that evaluates all neighbors and
applies only an improving swap cannot worsen the audited local objective.

**Implementation location.**

- `hibacaml/control/search.py:ExactSearchService.local_one_swap`
- `hibacaml/control/support.py:one_swap_neighbors`
- `hibacaml/types.py:LocalSwapRow`

**Implementation details.**

`one_swap_neighbors` replaces one member of the current nonshared support with
an inactive adaptive column. An all-adaptive support of three has
`3 * (15 - 3) = 36` neighbors. After one reserve has joined the support, there
are 13 unused adaptive columns and 39 neighbors.

`local_one_swap` scores the current support, all local neighbors, and filtered
replay-bank candidates under the penalized objective. It accepts the best
candidate only if the penalized gain exceeds `local_swap_margin`. It records all
audited rows in `local_swap_tables`.

**Alignment status.** With the default positive margin an accepted swap improves
the penalized objective on its audit bundle. This local comparison supplies no
guarantee about retention after subsequent training.

### 2.7 Bayesian Resistance / Precision-Weighted Updates

**Paper purpose.** The paper states that higher posterior precision inside
modules should reduce damage from mistaken gate openings. In ColBa terms,
inner/reusable motifs should resist destructive perturbation more than outer
task-local material.

**Implementation location.**

- `hibacaml/nodes/micro_columns.py:ShellBankInputNode`
- `hibacaml/nodes/micro_columns.py:ShellBankRecurrentNode`
- `hibacaml/nodes/micro_columns.py:ShellBankResidualNode`
- `hibacaml/control/shells.py:precision_weight_gradients`

**Implementation details.**

Shell nodes include `log_precision_{shell}` biases. Forward passes multiply
activated shell outputs by `sigmoid(log_precision)`. During optimizer updates,
`precision_weight_gradients` preconditions shell gradients by an inverse factor
derived from the current precision:

```text
factor = max(floor, 1 / (1 + strength * sigmoid(log_precision)))
```

When `enable_precision_update_resistance` is true, higher precision attenuates
the shell gradient entering AdamW. Adam's moments and weight decay also
determine the final displacement, which need not scale by this factor.
Split-MNIST enables this setting. Full-MNIST and both CIFAR runners disable
it. Split-CIFAR-10 applies the separate write policy in section 3.

**Alignment status.** Partially implemented. The code has a precision-resistance
mechanism consistent with the theorem's intent, but it is not full Bayesian
posterior inference with covariance matrices. It is a practical scalar/vector
precision proxy integrated into the gradient path.

### 2.8 Hierarchical Bias and Composer

**Paper purpose.** The ColBa Split-MNIST setup uses patch-level processing plus
coarser quadrant/global auxiliary targets, with consistency losses, to bias the
system toward local-to-global compositional structure. A small attention-style
composer combines active columns.

**Implementation location.**

- `hibacaml/data/common.py:_hierarchy_targets`
- `hibacaml/graph/builder.py:create_hibacaml_structure`
- `hibacaml/nodes/composer.py:ColumnComposerNode`
- `hibacaml/nodes/composer.py:ScaledAddNode`
- `hibacaml/training/shared.py:hierarchy_parent_child_penalty`

**Implementation details.**

`_hierarchy_targets` builds quadrant-aware soft labels by measuring normalized
image mass in each quadrant. `hier_mid` receives shape
`(mid_targets, output_dim)`, while `hier_global` receives the global task target.

#### Hierarchy target construction and cross-entropy losses

The hierarchy losses are auxiliary objectives for the current example. They are
not losses from previous tasks. Previous-task quantities such as
`old_worst_loss` and `old_mix_loss` belong to support search and
continual-learning evaluation instead.

The **global hierarchy target** uses the same class coordinates as the main
classifier. In default Split-MNIST Class-IL those coordinates are the ten
digits from T0 onward. In Task-IL the pair `(2, 3)` maps digit `2` to
`[1, 0]` and digit `3` to `[0, 1]`. The `hier_global` head predicts that
target from `active_feature_summary`. In either protocol the final class
prediction comes from the pooled column logits plus composer correction.

The **mid-level targets** are quadrant-aware soft class targets. With the
default `mid_targets = 4`, `_hierarchy_targets` splits each normalized image
into four quadrants. For quadrant `q`, it computes

```text
m_q     = mean(abs(image_quadrant_q))
alpha_q = m_q / max(max_r(m_r), 1e-6)
```

Let `y` be the example's one-hot task target and let `u` be the uniform class
distribution. The target for quadrant `q` is

```text
y_mid_q = u + alpha_q * (y - u)
```

Thus a quadrant with greater mean absolute normalized activation receives a
target closer to the hard class label, while a lower-activation quadrant
receives a softer, less certain target. For a binary example with
`y = [1, 0]`:

| `alpha_q` | Mid-level target |
|---:|:---|
| `1.0` | `[1.00, 0.00]` |
| `0.8` | `[0.90, 0.10]` |
| `0.3` | `[0.65, 0.35]` |
| `0.0` | `[0.50, 0.50]` |

The `hier_mid` head produces one class distribution for each mid-level target,
so its default output shape is `(4, output_dim)`. Its input is still the shared
`active_feature_summary`; the quadrant information affects target construction,
not the tensor fed directly into the head. If `mid_targets` is not `4`, the
implementation falls back to repeating the hard class target that many times
instead of constructing quadrant-aware targets.

For one example, the supervised cross-entropy portion of the objective is

```text
L_CE = CE(y, p_task)
     + lambda_mid * sum_q CE(y_mid_q, p_mid_q)
     + lambda_global * CE(y, p_global)
```

The default weights are `lambda_mid = 0.06` and `lambda_global = 0.03`; the
main task cross-entropy has weight `1.0`. The mid-level implementation sums over
the four target distributions before the batch mean.

The parent-child consistency term additionally encourages the average
mid-level prediction to agree with the global prediction:

```text
p_mid_parent = mean_q(p_mid_q)
L_parent_child = lambda_parent * mean_class(
    (p_mid_parent - p_global) ** 2
)
```

Its default weight is `lambda_parent = 0.04`. The reported composite also
includes the composer auxiliary penalty. Both learners differentiate all five
named terms. In backprop, targets remain outside the graph and the five terms
are differentiated end to end. In predictive coding, the three weighted
cross-entropies are graph energies on clamped target nodes, while the
parent-child and composer terms are explicit factors: `HiBaCaMLPCInference` adds
them to the settling latent gradients, and the PC update adds their local
parameter gradients for the nodes producing their operands (EXPERIMENTS.md,
section 2.2).

In the graph, `active_feature_summary` averages the active column features and
feeds both softmax heads, `hier_mid` and `hier_global`. The learner computes
the parent-child penalty from those two head predictions.

`ColumnComposerNode` stacks per-column gated features and certificate vectors,
builds a certificate-derived prior, applies query-conditioned residual attention
over active columns, and produces a correction vector. Its gate keeps at most
`composer.topk` active columns (default 3): it keeps exactly the indices returned
by `jax.lax.top_k`, so tied scores can never enlarge the selected set. `ScaledAddNode` combines
the pooled column logits with `composer.scale * correction` (default scale
0.42) before softmax.

The composer has two entry points over a shared core. The node's `forward` calls
`composer_correction`, which stops at the correction vector, because that is all
the graph needs. `composer_details` continues on to the gate
auxiliary penalty (`aux_penalty`, part of the objective) and the reported
diagnostics (`gate_entropy`, `prior_kl`, `gate_dev`, `top1_mass`,
`effective_k`). For scoring, `composer_details_from_runtime` reads the feedforward
state under backprop and the settled state under predictive coding.

**Alignment status.** Faithful in purpose. The implementation's composer works
over per-column feature vectors and certificates rather than an explicitly
per-token representation at the final combiner. Patch tokens are processed
inside the column graph before feature pooling.


## 3. Split-CIFAR-10 Mechanisms

The CIFAR runners add a learned visual stem. Split-CIFAR-10 uses a restricted
support search and scheduled shell audits over its 40-column pool. The
controllers are specified in full in
[COLUMN_REUSE_AND_SHELL_ADAPTATION.md](COLUMN_REUSE_AND_SHELL_ADAPTATION.md).

**Convolutional stem.** Five 3x3 convolutions (channels 32, 64, 64, 128, 128;
strides 1, 2, 1, 2, 1) and a 2x2 average pool turn a 32x32x3 image into a 4x4
grid. Each grid cell plus its two normalized coordinates is one token, giving 16
tokens of 130 dimensions (`HiBaCaMLConfig.token_grid`, `patch_token_dim`). The
stem is shared by all columns.

**Exact write protection.** In Split-CIFAR-10, from the second task on, a
`WritePolicy` (`hibacaml/training/write_policy.py`) decides which parameter
coordinates an update may change and by how much. It freezes the stem and the
composer's feature/output maps, lets only the current support's columns learn,
freezes the feature pools of shared and reused columns, and scales each shell
unit's update in shared and reused columns by its label (kernel units frozen;
tiers 1-3 at increasing rates). The task's fresh columns learn at the full rate.
Full-CIFAR-10 installs no policy; its active columns train throughout. The policy masks gradients before
clipping, masks and scales the AdamW updates, then restores the exact original
bytes of every protected coordinate.

**Restricted column reuse.** T0 takes four fresh columns. At later boundaries
the default teacher compares four fresh columns with variants that replace the
highest-index fresh column with one previously learned column. A diagnostic
null trial substitutes a reserve column. Each trial starts from the same main
model state and trains on the same single pass of current-task fit batches.
Learned-column variants qualify through a positive validation objective gain
over fresh, a positive simultaneous bootstrap lower bound and a net loss of
at most one percentage point of correct predictions on each old validation task.
The teacher installs the winning support and write policy on the parent, which
continues training from its own optimizer state. The `fixed_fresh` and `replay`
controls choose their permitted supports directly and perform zero trial updates.

**Audited shell adaptation.** At scheduled epochs the controller gathers usage
evidence across contexts. An eligible promotion pairs an outer-shell unit
with an inner-shell unit. The default `role_relabel` exchanges their labels,
updates per-unit write rates, and records whether predictions and per-example
cross-entropies stayed identical at fixed certificates. In `slot_swap` mode, isolated clones
test the joint physical patch against all seen validation tasks under per-edit
and cumulative old-task harm caps. A failed joint proposal can fall back to
passing per-column subsets or their union. The installed patch can move
incoming weights, biases, log precision and the matching Adam moments.

Scheduled functional rounds then audit same-tier inhibition on shared, reused
and fresh columns and recoverable pruning on fresh columns. The no-edit
comparator includes any installed promotion. At most one inhibition or prune
patch wins on validation objective, simultaneous bootstrap and old-task harm.
With promotions off the controller records shadow nominations. With structure
off it still gathers usage and evaluates the comparator while installing zero
edits.

## 4. Exact Matches, Deviations, and Missing Ideas

### Exact or Close Matches

- Two-level architecture: implemented through support control plus internal
  shell/certificate control.
- Split-MNIST presents five successive digit pairs. The default Class-IL
  classifier predicts across all ten digits, including classes outside the
  current pair. Task-IL maps each supplied pair onto the same two outputs.
- Column pool size and partition: defaults match 20 total, 2 shared, 15
  adaptive, 3 reserve.
- Sparse active support: 2 shared plus 3 nonshared columns.
- Hierarchical bias: implemented via quadrant/global targets and consistency
  penalty.
- Internal certificates: implemented as `ColumnCertificate` summaries and used
  in composer priors and support posterior scoring.
- Teacher-first boundary control: implemented with exact enumeration,
  shortlisting, phi rollout scoring, and audited objective terms.
- Local one-swap teacher: implemented with strict improvement margin.
- Demotion-swap teacher: implemented as conservative audited internal swaps.
- Precision resistance: implemented as precision-conditioned gradient scaling.

### Deviations and Simplifications

- Candidate count differs: paper text cites `18 choose 3 = 816`; code ordinary
  search is adaptive-only `15 choose 3 = 455`, with reserve candidates added
  only through reserve recruitment.
- One-swap neighborhood count differs: code adaptive-only neighbors are
  `3 * 12 = 36` in the default state, while the paper's simplified count uses
  a larger inactive pool.
- In the Task-IL control a single two-output graph serves all pairs through
  target remapping, saved supports and task queries. The Class-IL default
  uses global digit labels, a single ten-output graph and a zero query.
- Patch tokenization keeps the paper's raw patches and coordinates but has
  no shared learned embedding, which every task would train outside the support
  mask; the Split-MNIST runner uses one flattened `28 x 28` token instead of
  sixteen `7 x 7` patches.
- The three paper micro-column roles map to `b_micro`, recurrent `k_micro`
  depth nodes, and `l_micro`, with implementation-specific lateral wiring.
- Internal Bayesian state is a precision/certificate approximation rather than
  full posterior inference.
- All runners default to backpropagation. Both MNIST runners also provide
  the predictive-coding learner.
- The composer operates over pooled column features rather than directly
  exposing a final per-token attention output.
- Paper-reported offline audit result tables are not part of the implementation
  documentation and are not used here.
- CIFAR-10 adds a shared convolutional stem in front of the columns, which the
  papers do not specify.
- For Split-CIFAR-10, exhaustive support search is replaced by restricted column
  reuse (one learned column may replace one fresh column), and the per-step shell
  edits are replaced by audited shell adaptation rounds at fixed epochs.
- The Split-CIFAR-10 reference exchanges unit labels. Its physical-swap
  control exchanges eligible nonkernel parameters and their corresponding
  Adam moments after a harm audit.

### Missing or Future-Facing Ideas

- The training support policies are the MNIST teacher search and the CIFAR
  restricted allocator. The fitted prototype router serves Split-MNIST
  inference. A router that controls the training trajectory or routes
  Split-CIFAR-10 images remains future work.
- Class-incremental CIFAR-10 (a shared ten-way head) is not implemented; the
  CIFAR continual-learning runner is task-incremental.
- Reinforcement-learning extension: conceptual only.
- Transformer/wavelet integration: conceptual only.
- Quantitative verification of adequacy parameters `epsilon_app`, `g`, and `h`:
  not implemented as a measurement suite.
- Task-confusion graphs remain future work. Split-MNIST Class-IL currently
  reports a ten-class confusion matrix, per-digit recall, and accuracy split by
  whether routing chose the example's own support.


## 5. Pseudocode Summary

Default Split-MNIST Class-IL trains a fresh model and acquires one router
bank. At each boundary it reports ten-way accuracy on mixed test images from
all digit pairs seen so far.

```text
cfg = default MNIST config with runner overrides, run seed, task_local_heads=False
tasks = build_split_mnist_tasks(cfg) with zero composer queries and sealed per-pair test loaders
structure = create_hibacaml_structure(cfg, inference, FeedforwardStateInit())
params = initialize_params(structure, seed)
trainer = HiBaCaMLBackpropTrainer(cfg, structure, params, tasks)
router = empty bank for the selected MNIST routing profile

fixed = (2, 3, 4)  # nonshared columns, with shared columns 0 and 1 also active
for each future task j = T1 through T4:
    initial_accuracy[j] = test accuracy of the untrained model on j using fixed and a zero query
trainer.exact_search.install_fixed_initial()  # install fixed and cfg.phi, score validation once, record zero rollouts

for task in tasks:
    if task has no current support:  # T1 onward
        bundle = boundary audit data
        support_rows = score all adaptive supports
        maybe add reserve-recruitment supports
        shortlist = best support posterior rows
        controller_rows = rollout(shortlist x phi_candidates)
        accepted_support = replay/local/original reselection(best rollout)
        trainer.set_current_support(task, accepted_support, phi)

    for each epoch:
        for batch in task.train_loader:
            update model and continuous optimizer state on the current support
            apply the selected shell editor and refresh its certificates
            run demotion, certificate refresh and local support maintenance when due
        evaluate current-task validation under the supplied support, restoring training RNG

    freeze the actual training support and report supplied-support validation
    save the model checkpoint
    record the learning-state signature
    acquire one router entry from ordered raw current-task fit images and the frozen support
    if the frozen support repeats an earlier whole support:
        keep the checkpoint and earlier banks, record duplicate_support, stop as incomplete
    save the cumulative bank paired to the checkpoint
    for each mixed batch of seen test images:
        route raw images, group by selected support, predict from original normalized images
        restore row order and score the ten-way predictions against global digit labels
    if there is a next task j:
        pre_accuracy[j] = routed test accuracy on the same rows of j using the current model and bank
        record forward transfer for j as 100 * (pre_accuracy[j] - initial_accuracy[j]) percentage points
    write predictions and summary
```

With `PROTOCOL = "task_il"`, Split-MNIST uses task queries and a binary graph.
It reports test performance under saved supports and exports the Task-IL
snapshots. Backprop can additionally acquire the router and evaluate it on
validation against the supplied support with the same zero query.

Split-CIFAR-10 defaults to restricted reuse and role relabelling.

```text
cfg = make_hibacaml_config("cifar") with the Split-CIFAR-10 overrides
tasks = build_split_cifar_tasks(cfg)
structure, trainer = build_trainer(cfg, tasks, "backprop", shared_k_connectivity="kernel-only")
initialize physical tier labels before T0

for task in tasks:
    if task is T1:
        record the first protected optimizer step before selection
    if task is T0: choose fresh
    else: trial fresh, one-learned-column variants and diagnostic null on clones
          choose fresh or a qualifying learned-column variant using validation
    commit the condition's support on the real model
    from T1 onward, install the condition's write policy before training

    for epoch in range(epochs_per_task):
        for batch in task.train_loader:
            params, optimizer_state = compiled_update(params, optimizer_state,
                                                      batch, support, write_policy, rng)
            refresh certificates periodically
        if a shell-adaptation round is scheduled:
            observe usage and the current validation comparator
            perform eligible relabels or audited physical swaps
            on functional rounds, audit inhibition/pruning and install at most one
        validate

    freeze support snapshot
    evaluate every seen task under its saved support
    write run records
```

