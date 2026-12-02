# Restricted Column Reuse and Audited Shell Adaptation

This document specifies the two controllers that the Split-CIFAR-10 runner
(`experiments/split_cifar.py`) uses in place of the exhaustive support search of the
MNIST path, and the write protection they rely on:

- **Restricted column reuse** (`hibacaml/control/reuse.py`) chooses each task's
  support at its boundary. A task may adopt at most one column learned on an earlier
  task; otherwise it takes fresh, unused columns.
- **Audited shell adaptation** (`hibacaml/control/structure.py`, arithmetic in
  `hibacaml/control/roles.py`) edits the inside of columns during training: it
  promotes useful shell units inward, inhibits redundant ones and prunes weak ones.

In the default configuration, the teacher can replace a fresh column with a
learned one when its short trial passes a paired validation bootstrap and an
old-task harm cap. Inhibition and pruning use the same gain test and an
additional cumulative harm cap. A role relabel must preserve predictions and
per-example cross-entropies exactly under fixed certificates. Physical swaps
must pass the old-task harm caps. See the
[algorithm](ALGORITHM.md) and [runner settings](EXPERIMENTS.md).

Terms: tasks are `T0` to `T4` in order. A column's *support* membership makes it
active for a task. Each column has a feature pool and five shell nodes, `B`, `K0`,
`K1`, `K2` and `L`, each with 92 units: 32 kernel units and shells of 10, 20 and 30
units. Every unit has a *label* (0 kernel, 1-3 shell tier), separate from its
physical slot.

## 1. Write Protection

From `T1` onward, the runner installs a `WritePolicy`
(`hibacaml/training/write_policy.py`) on the trainer. It has three fields:

- `trainable_columns`: the shared columns plus the task's own columns; every other
  column's parameters are frozen;
- `frozen_feature_pools`: the shared columns, plus a reused column;
- `unit_scales`: a per-unit write rate. In shared columns and a reused column, each
  unit's rate depends on its label: `LABEL_WRITE_SCALES = (0.0, 0.0414, 0.1242,
  0.3727)` for labels 0-3, so kernel units never change and outer shells adapt
  fastest. The task's fresh columns learn at rate 1.

Installing any policy also freezes the convolutional stem and the composer's
`feature_proj` and `out_proj` weights. The compiled update masks protected gradients before the
gradient clip, masks and scales the AdamW update, and finally restores the original
bytes of every protected coordinate, so protected values stay exactly unchanged
(signed zeros included), not merely close.

Before `T1`'s support is chosen, the runner records byte digests for the
permanent protections on the stem, composer maps, and shared columns' kernel
and feature-pool leaves. When a column is reused for the first time, its kernel and feature-pool
leaves are added. These references are never refreshed. The runner checks them
after every epoch, after every shell-adaptation round and at every task boundary,
and stops with an `IntegrityError` naming any leaf that changed. A separate
boundary-to-boundary check covers every adaptive and reserve column outside
the current support. The summary's
`protection_activation_step` is the first optimizer update covered (1,051, the first
update of `T1`).

## 2. Restricted Column Reuse

### 2.1 Candidate conditions

`ColumnAllocator` keeps the unused adaptive columns (31 at the start) and the
committed support of every task. At a boundary it lists the permitted *conditions*
without consuming anything:

- **fresh**: the four lowest-index unused adaptive columns. At `T0` this is the only
  condition (columns 3-6).
- **reuse** (`reuse_col<c>`): for each distinct nonshared column `c` in a committed support, the
  first three fresh columns plus `c`. The highest fresh column is the only slot that
  can be displaced.
- **null** (`null_col<r>`): the first three fresh columns plus the first reserve
  column (34). This is a diagnostic comparison only and can never be adopted.

A condition's `writable` columns are the ones it newly allocates: all four for
fresh, the first three for reuse and null. Committing a condition removes only those
from the unused pool, so a displaced fresh column stays unused, keeps its initial
parameters and is drawn again at the next boundary. Supports are committed once per
task, in order, and must equal one of the listed conditions exactly. If fewer than
four unused columns remain, the run stops instead of falling back.

### 2.2 Isolated trials

At every boundary after `T0`, under the default `restricted_reuse` policy:

1. One pass over the current task's fit data is materialized from an independent
   seed (`task_seeds(seed, task)["trial"]`): 35 batches, shared by every condition.
2. Each condition runs on an `isolated_clone()` of the real model: same parameters,
   optimizer state, certificates, role labels and random key, and its own copy of
   every data loader. The condition's support and write policy are installed on the
   clone. A reused or null column trains like a shared column: its kernel and
   feature pool are frozen and its shells learn at their label rates, while its
   output logits learn normally.
3. The clone trains on the 35 batches through the ordinary per-update path,
   including scheduled certificate refreshes, but no shell adaptation. A non-finite
   loss stops the run.
4. After training the runner checks that the clone advanced exactly 35 optimizer
   steps, that its role labels did not change, that every protected leaf is
   unchanged, and that no adaptive or reserve column outside the condition's support moved. The real
   model's learning state must also be unchanged.
5. The clone is evaluated on the validation split of every task seen so far (old
   tasks under their saved supports, the current task under the condition's
   support), without refreshing certificates and with the random key restored. The
   evaluation keeps the per-example labels, predictions and cross-entropies and
   checks them against the report: counts, finiteness, and agreement of the
   reported cross-entropy with the float64 mean of the per-example values within
   `1e-6`.

Old tasks' fit and test data are never read during selection.

### 2.3 Objective, bootstrap and harm cap

For each condition, with task cross-entropies taken as float64 means of the
per-example values:

```text
J = CE(current task) + max over old tasks CE(old) + 0.5 * mean over old tasks CE(old)
```

Lower is better. For each learned candidate `c`, the observed gain over fresh is
`G_c = J(fresh) - J(c)`.

The gains are tested together by a paired bootstrap (`bootstrap_guard`): 9,999
resamples, drawn within each task and true class, with the same draws applied to
fresh and every learned candidate. The worst-old-task term is recomputed inside every
resample. With `G*_c` the gain in a resample,

```text
Z      = max over candidates of (G*_c - G_c)
margin = max(0, 95th percentile of Z, method "higher")
L_c    = G_c - margin
```

The bootstrap estimates simultaneous lower bounds on the gains across the learned
candidates. The null trial contributes to the diagnostics and row-pairing check.
Only fresh and the learned candidates enter the bootstrap.

The harm cap compares integer correct counts with fresh on each old task:
`lost = correct(fresh) - correct(c)`, and the task passes when
`100 * lost <= 1 * examples`. The cap is a net decrease in correct predictions
of at most one percentage point per old task.

### 2.4 Decision and commit

A learned candidate qualifies only if `G_c > 1e-12`, `L_c > 1e-12` and every old task
passes the harm cap. The qualifying candidate with the lowest `J` wins, ties going to
the lower column index. If none qualifies, fresh wins. Inhibition and pruning
share this decision rule (`decide`) and bootstrap.

Only the decision reaches the real model: the allocator commits the condition, the
reused column's references are added to the protection digest on its first reuse,
and the condition's support and write policy are installed. Every trial-trained
state is discarded. Training of the task then continues from the real model's own
state.

### 2.5 Controls and accounting

The runner's `SUPPORT_POLICY` setting selects how supports are chosen:

- `restricted_reuse` (default): the trials above;
- `fixed_fresh`: always the fresh condition, with no trials;
- `replay`: read the selected conditions from `REPLAY_SOURCE`, with no trials.
  The reader accepts current `support_selection.boundaries[].selected` records
  and historical `pilot.selection.decisions`. It validates each requested task's
  kind, reused column, support tuple and newly writable columns against the
  chronological allocation before training.

Trial updates are counted from the optimizer's step counter on each clone (also
when a trial fails part-way) and reported separately from main training. With five
tasks the trials run at most `35 * (6 + 10 + 14 + 18) = 1,680` updates (fresh, every
earlier nonshared column and the null at each boundary). Reuse can shrink later
candidate lists. The maximum is 6,930 optimizer updates including main training.
Fixed-fresh and replay execute only the 5,250 main updates in the full profile.

`run_summary.json` records each boundary's fresh draw, candidates, unused columns
before and after, selected condition and displaced column under `support_selection`.
Trial boundaries also record the seeds, bootstrap margin and trial results.
Each trial reports `J` and its terms, per-task accuracy and cross-entropy, harm
against fresh and the model at task start, and the current-task accuracy
difference to fresh in percentage points. Only the learned candidates have gain,
lower bound, qualification and rejection reasons. Boundaries without trials have an
empty `conditions` map and zero trial updates. The summary includes committed
support history and separate main/trial update counts.

## 3. Audited Shell Adaptation

### 3.1 Schedule

`StructuralController` runs *rounds* from the runner's end-of-epoch hook, before
that epoch's validation:

- **audit rounds** at epochs 5, 10, 15, 20 and 25 of every task from `T1`;
- a **handoff round** at the final epoch (30) of every task from `T1` except the
  last one in the run.

A five-task run therefore has 23 rounds. Rounds perform no optimizer update and
never run inside support trials.

Every round first evaluates the current model on the validation split of every
seen task, records `comparator_J`, and samples unit usage. Promotion runs before
the inhibition/pruning audit. An installed promotion supplies the updated
validation reports and per-example arrays for that audit's `no_edit` comparator.

| Round | Promotion opportunity | Inhibition/pruning opportunities |
|---|---|---|
| Audit, epoch 5 | none | inhibition |
| Audit, epochs 10-20 | tier 3 to tier 2 | inhibition, pruning of label 3 |
| Audit, epoch 25 | tier 3 to tier 2 | inhibition, pruning of labels 3 and 2 |
| Handoff | tier 2 to tier 1 | none |

### 3.2 Eligibility

| Column | Promotion | Inhibition | Pruning |
|---|---|---|---|
| Shared | B, K0-K2, L | B, K0-K2 | none |
| Reused this task | B, K0-K2, L | B, K0-K2 | none |
| Fresh this task | none | B, K0-K2 | B, K0-K2, L |
| Inactive | none | none | none |

Kernel units are never promoted, inhibited or pruned. Every parameter edit is
audited on all seen tasks, including tasks that never used the edited column.

### 3.3 Usage evidence

Unit usage is the mean absolute activation of each shell unit over a batch and its
tokens, computed in float32. A *context* is a task whose data the column has seen:
every seen task for a shared column, and for a reused column the earlier tasks that
used it plus the current task. For each context task the round draws one shuffled,
unaugmented 500-image validation batch from a seed derived from the run seed, the
context task, the current task, the epoch and a fixed tag. It runs inference under
that task's support without refreshing certificates. The original loaders and the
random key are untouched.

### 3.4 Promotion and demotion

For each eligible node, with outer label `o` (3, or 2 in a handoff round) and inner
label `o - 1`:

1. The node needs at least two contexts.
2. In each context, a unit is *used* when its usage reaches the median usage of the
   node's inner-label units in that context.
3. The promoted unit is the outer-label unit used in the most contexts (at least
   two), then with the highest mean usage, then the lowest slot.
4. Its partner is the inner-label unit used in the fewest contexts, then with the
   lowest mean usage, then the lowest slot. It must be used in strictly fewer
   contexts than the promoted unit.
5. Units that already moved during the current task are excluded (dwell).

Each round can install at most one pair per node. With the default `SHELL_EDIT_MODE = ROLE_RELABEL`, installation exchanges the two units'
labels, increases the role revision by the number of pairs, and rebuilds the write
policy's unit-scale table from the new labels. No parameter, optimizer moment,
random key or certificate changes. The runner then re-evaluates every seen
validation task and requires byte-identical predictions and per-example
cross-entropies. If they differ, labels, revision and policy are restored and the
run stops. The new labels affect certificates at the next scheduled refresh and
write rates from the next update.

With promotions switched off, the same pairs are recorded as *shadow* nominations;
they are not installed and do not count toward dwell.

With `SHELL_EDIT_MODE = SLOT_SWAP`, nominations exchange nonkernel incoming
weights, biases, log precision and the matching Adam moments. In the recurrent
matrices, the controller zeros the exchanged rows and columns and transfers the
two self-diagonal values. Role labels stay in their physical slots.

The controller audits the joint set of physical patches on a clone against the
per-edit and cumulative old-task harm caps. If that set fails, it audits
per-column subsets. It uses a sole passing nonempty subset directly and tries
the union when several pass. If the union fails, it selects the passing subset
with the lowest `J`, breaking ties by lower column index. With no passing
nonempty subset, the controller installs no swap. Each installed set must
reproduce the audited predictions exactly and the per-example cross-entropies
within `1e-6`. A passing physical
swap can change the function and supplies the comparator for subsequent inhibition
or pruning. Physical-swap acceptance uses the harm caps without a bootstrap gain
requirement.

### 3.5 Same-tier inhibition

One inhibition proposal per eligible column covers its B and K nodes. For each tier
label `t` in 1-3, with `W` the incoming feed-forward weight columns of the units carrying that
label (K nodes' recurrent weights are not included):

```text
W_hat      = W / (||W|| + 1e-8)                        (per column)
r          = mean over columns of max(W_hat^T W_hat - I, 0)   (denominator n)
adjustment = r;  twice: adjustment = r + 0.5 * adjustment
adjustment = 10 * (s_t * adjustment),   s = (0.30, 0.18, 0.08) for tiers 1-3
z_new      = max(z - adjustment, min(z, log(0.25 / 0.75)))
```

`z` is the unit's log precision (its gate is `sigmoid(z)`). The update pushes
redundant units' gates down toward 0.25 but never raises a gate that is already
below that floor. Only log-precision coordinates change, computed in float32 on the
host from the pre-edit weights; optimizer moments are untouched.

### 3.6 Recoverable pruning

Only the current task's fresh columns can be pruned. The round draws one augmented
256-image batch of the current task's fit data from a seed derived from the run
seed, the task, the epoch and a fixed tag, shared by all fresh columns. For each
fresh column and each eligible label, label 3 first and then label 2, each node's
units carrying that label are scored:

- **live**: incoming feed-forward weight norm `> 1e-6` and gate `> 0.2`;
- **weak usage**: usage below `0.10 x` the median usage of that label's units;
- **low score**: `gate * incoming norm - same-label redundancy` at or below the
  label's 0.125 quantile (NumPy's default linear method).

Medians and quantiles are over all units of the label, live or not. A unit is a
weak live unit when it meets all three conditions. The node with the most weak live
units supplies all its weak live units to one proposal. Ties go to the node with
higher mean label redundancy, then to the earlier node. Each column-label hit
produces a separate proposal for validation.

Pruning a unit zeroes its incoming weight column and bias, zeroes the incoming
recurrent column for K nodes (each unit's connection into the pruned unit), sets
its log precision to `-4.0`, and zeroes the matching Adam first and second moments.
The recurrent column includes the self-connection. Outgoing connections to
unpruned units and downstream weights retain their values. Later training can
regrow a pruned unit.

### 3.7 Proposals, audit and installation

Proposals are built from the same post-promotion model, in a fixed order:

1. shared-column inhibition (`S-INH`), ascending column;
2. reused-column inhibition (`R-INH`);
3. fresh-column inhibition (`F-INH`), ascending column;
4. fresh-column pruning (`F-PRUNE`), ascending column, then label 3 before 2.

They get IDs `<family>_<index>` with a two-digit index (`S-INH_00`), numbered
across all rows. More than 16 rows stops
the run as an error; the Split-CIFAR-10 layout reaches at most 15.

A sparse *patch* lists the exact parameter and moment coordinates changed by a
proposal and their old and new values. Digests bind the patch to its parent
parameters, optimizer state and role labels. The controller records empty
patches as `noop`, then fingerprints nonempty edits to identify duplicates as
`alias`. Only unique nonempty patches reach the validation audit. Every patch
must preserve protected leaves.

Each remaining patch is applied to its own isolated copy of the model, with no
optimizer update, and evaluated on every seen task's validation split. The family is
scored against `no_edit` with the same objective `J`, the same simultaneous
bootstrap and the same decision rule as column reuse. The round uses one set of
bootstrap draws across the functional candidates and their comparator.
A patch qualifies only if, on every old task, it passes both:

```text
per-edit:    100 * lost <= examples
cumulative:  100 * (net_lost + lost) <= examples
```

`net_lost` is the cumulative net loss of correct old-task predictions realized by
earlier installed edits. It is signed (improvements earn credit back), carries
across tasks and is never reset; ordinary training drift does not count.

At most one inhibition or pruning patch can win per audit round, in addition to
any promotions already installed. Among qualifying candidates the lowest `J`
wins, then the lowest column, then the earliest proposal. The controller
revalidates the winning patch against the live model, installs its parameter and
moment edits, increments the parameter revision by one, and clears the cached
graph state. It checks the changed coordinates and protected leaves before
re-evaluating every seen task.

The result must match the audit exactly in correct counts and within `1e-6` in
per-example cross-entropy. If any step fails, the previous model, optimizer state,
revision and cache are restored and the run stops. Only after success are the harm
ledger and counters updated.

### 3.8 Round invariants and records

A round must leave unchanged: the optimizer step and Adam count, the random key, the
loader positions, the saved supports, and the certificates and shell statistics.
Revisions must change by exactly the installed parameter edits and label exchanges,
and a round that installs nothing must leave the whole learning state unchanged.
Rounds cannot nest, and each (task, epoch, round kind) runs at most once.

`run_summary.json` groups the following records under `structural_control`.

- Switches and schedule, including requested and effective promotions.
- Each round’s starting comparator `J`, install counts and family statuses.
  `S-PROMOTE` and `R-PROMOTE` identify nominations in shared and reused columns.
- Every inhibition or pruning proposal, with its ID, column, coordinate count,
  selection flag and status (`noop`, `alias` or `audited`). An alias names the
  original proposal. Audited rows also give `J`, gain, lower bound, per-task
  harm, qualification and rejection reasons.
- Individual promotion nominations marked `installed`, `shadow` or, in physical
  mode, `not_installed`.
- The harm ledger, including predicted and observed changes in correct counts at each
  installation, cumulative net loss of correct predictions, and training drift between rounds.
- Totals and activity counts.

Each family receives one status per round.

- `switched_off` when the applicable switch disables the family
- `not_due` when the round does not schedule the family
- `no_proposal` when a scheduled family produces none
- `noop_or_alias` when all its functional proposals are empty or duplicates
- `failed_acceptance` when the family has audited proposals and none qualify
- `qualified_not_selected` when at least one proposal qualifies and another family wins
- `not_installed` when a physical-promotion family had nominations and installed none
- `installed` when the controller installs an edit from the family

Activity counts are rounds per family and status. The `totals` section records
individual label exchanges in `relabel_pairs`, accepted inhibition/pruning patches
in `functional_installs`, and physical promotion patches in `swap_patches` only
when the physical editor is selected. A family can install some physical
nominations while others carry the individual status `not_installed`.

`STRUCTURE = "off"` keeps the comparator, the usage sampling and shadow nominations
but installs nothing. `PROMOTIONS = "off"` keeps inhibition and pruning and records
promotions as shadows.

## 4. Counting Updates, Edits and Label Changes

Three counters are kept separately:

- **optimizer updates** (`global_step`, equal to the Adam step count): 1,050 per
  task, 5,250 for five tasks; support trials run on clones and are counted
  separately;
- **parameter revision**: optimizer updates plus installed inhibition/pruning
  patches and installed physical promotion patches;
- **role revision**: installed label exchanges.

After every task the runner requires
`global_step == adam_count ==` completed updates,
`params_revision == global_step + functional_installs + swap_patches` (zero
physical patches in role-relabel mode),
`roles_revision == installed label exchanges` and one training pass per epoch. It
also requires that no dropped columns were recorded, that the saved supports equal
the committed allocation, that no adaptive or reserve column outside the task's
support changed, and that the protected leaves are unchanged.

## 5. Constants

| Constant | Value | Code |
|---|---|---|
| Objective weights (current, worst old, mean old) | 1.0, 1.0, 0.5 | `reuse.TEACHER_WEIGHTS` |
| Bootstrap resamples / confidence / quantile method | 9,999 / 0.95 / `higher` | `reuse.BOOTSTRAP_RESAMPLES`, `BOOTSTRAP_CONFIDENCE`, `QUANTILE_METHOD` |
| Strict gain tolerance | `1e-12` | `reuse.STRICT_TOLERANCE` |
| Old-task harm cap | 1% (per edit and cumulative) | `reuse.HARM_CAP_PERCENT` |
| Cross-entropy agreement | `1e-6` | `reuse.CE_TOLERANCE` |
| Audit epochs | 5, 10, 15, 20, 25 | `structure.AUDIT_EPOCHS` |
| Promotion / pruning start epoch | 10 / 10 | `structure.PROMOTION_START_EPOCH`, `PRUNE_START_EPOCH` |
| Minimum promotion contexts | 2 | `structure.PROMOTION_MIN_CONTEXTS` |
| Inhibition strengths / dose / floor | 0.30, 0.18, 0.08 / 10 / 0.25 | `structure.INHIBITION_*` |
| Pruning weak fraction / score quantile / log precision | 0.10 / 0.125 / -4.0 | `structure.PRUNE_WEAK_FRACTION`, `PRUNE_SCORE_QUANTILE`, `PRUNE_LOG_PRECISION` |
| Maximum raw proposals per round | 16 | `structure.MAX_RAW_PROPOSALS` |
| Label write scales | 0.0, 0.0414, 0.1242, 0.3727 | `roles.LABEL_WRITE_SCALES` |
