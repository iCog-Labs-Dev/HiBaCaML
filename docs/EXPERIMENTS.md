# HiBaCaML: Experiments

This document describes the experiment runners in `experiments/`: the data each
uses, its configuration, how to run it, what it writes, and a reference result. The
method is explained in [ALGORITHM.md](ALGORITHM.md), the modules in
[CODE_STRUCTURE.md](CODE_STRUCTURE.md), and the Split-CIFAR-10 controllers in
[COLUMN_REUSE_AND_SHELL_ADAPTATION.md](COLUMN_REUSE_AND_SHELL_ADAPTATION.md).

| Runner | Protocol | Columns active | Controller | Command (from the repository root) |
|---|---|---|---|---|
| `experiments/split_mnist.py` | Split-MNIST: five sequential pairs, ten-way Class-IL by default | 2 shared + 3 per task | Fixed T0, teacher-selected later supports and image-routed Class-IL testing | `python -m experiments.split_mnist --seed 0` |
| `experiments/split_mnist_variants.py` | Five consecutive pairs of Fashion-MNIST, KMNIST or Kannada-MNIST | 2 shared + 3 per task | Fixed T0, then teacher | `python -m experiments.split_mnist_variants --seed 0` |
| `experiments/split_emnist.py` | EMNIST Letters, five groups or thirteen pairs, 26 outputs | 2 shared + 3 per task | Fixed T0, then teacher | `python -m experiments.split_emnist --seed 0` |
| `experiments/mnist.py` | Full-MNIST: one ten-class task | 2 shared + 15 (all adaptive) | None (fixed support) | `python -m experiments.mnist` |
| `experiments/cifar.py` | Full-CIFAR-10: one ten-class task | 4 shared + 5 (all adaptive) | None (fixed support) | `python -m experiments.cifar --seed 0` |
| `experiments/split_cifar.py` | Split-CIFAR-10: 5 binary tasks in sequence | 3 shared + 4 per task | Restricted column reuse and audited shell adaptation | `python -m experiments.split_cifar --seed 0` |

Install the dependencies with `pip install -r requirements.txt`. The continual benchmark runners and both CIFAR runners accept one experiment flag, `--seed` (default 0). Full-MNIST takes its settings from the file. All Class-IL and both CIFAR entry points require a GPU with JIT enabled. An exclusive UTC-timestamped directory under `runs/` holds each run’s results. Experiment settings live at the top of the corresponding runner.

## 1. Data and Tasks

### 1.1 Sequential class groups

Split-MNIST, its three ten-class variants and Split-CIFAR-10 use five consecutive class pairs in this order.

```text
(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)
```

EMNIST Letters covers A–Z in either five groups of 5, 5, 5, 5 and 6 letters or thirteen consecutive pairs. Both schedules use a 26-way readout from T0. [Letters schedules and matched checkpoints](#31-multi-dataset-backprop-benchmark)

The official training examples are split by a seed-controlled stratified
draw (`validation_fraction = 0.10`) into a *fit* split for parameter updates and a
*validation* split for scoring support choices and audited edits. Split-MNIST’s
per-batch shell edits observe the fit batch. The official test split is reserved for
reporting. `Task.loader(split)` returns the requested split and raises if it is missing.

For each task:

- labels are filtered to the classes in the scheduled group;
- task-local targets map the first class to index 0 and the second to index 1
  when `task_local_heads` is true;
- hierarchy targets are computed per batch;
- `TaskLoader` provides deterministic iteration with optional shuffling,
  augmentation and batch limits;
- Class-IL supplies a zero composer query when constructing the task. Task-IL uses the task’s one-hot query.

Both Task-IL runners use a single two-output readout. The task’s digit or object pair
determines the mapping to outputs 0 and 1. Split-MNIST Class-IL uses global digit
targets and a single ten-output readout from the first pair onward.

### 1.2 MNIST

Full-MNIST and Split-MNIST Task-IL load MNIST through `keras.datasets.mnist.load_data()`.
Split-MNIST Class-IL calls `load_benchmark_arrays("mnist")` once and passes the verified
arrays to task construction and mixed test evaluation. Both loaders default an unset
`KERAS_BACKEND` to `jax`. Images stay uint8 until batching. Each batch is normalized
by the MNIST mean/std and reshaped to `28 x 28 x 1`. Split-MNIST uses split seed
`cfg.seed + task_id`. MNIST loaders reuse one fixed shuffle order on every pass.

`build_full_mnist_task` creates one ten-class task with `task_local_heads=False`.
A seed-controlled stratified split partitions the official 60,000 training examples
into 54,000 fit and 6,000 validation examples; the official 10,000-example test set
remains separate.

### 1.3 CIFAR-10

`hibacaml/data/cifar.py` loads CIFAR-10 through Keras and normalizes each channel.
The fit split is augmented by a random crop of the zero-padded (4 pixels) image and
a random horizontal flip, reshuffled on every pass, and its last partial batch is
dropped. Held-out loaders are never augmented; the CIFAR runners evaluate them in batches
of 500.

`build_split_cifar_tasks` gives each task independent seed streams from
`task_seeds(seed, task_id)`: one for its fit/validation split, one for training
order and augmentation, one for support trials and one for the bootstrap. Each task
has 9,000 fit, 1,000 validation and 2,000 test images. `build_full_cifar_task`
builds one ten-class task with 45,000 fit, 5,000 validation and 10,000 test images.

### 1.4 Tokens

`PatchTokenizerNode` turns an image or feature map into tokens without parameters:

```text
input: (H, W, C)
  -> reshape into a grid of patch_size patches
  -> flatten each patch
  -> append normalized (y, x) coordinates
  -> output: (num_patches, ph * pw * C + 2)
```

The tokenizer has no learned projection. Each column’s `b_micro` learns a projection
from those tokens. On CIFAR the upstream convolutional stem is shared and trainable at T0.

- **MNIST.** The config default `patch_size = (7, 7)` gives 16 tokens of 51
  dimensions (used by Full-MNIST). Split-MNIST overrides it to `(28, 28)`: one
  flattened raw-pixel token of 786 dimensions.
- **CIFAR-10.** A shared convolutional stem (five 3x3 convolutions with channels
  32, 64, 64, 128, 128 and strides 1, 2, 1, 2, 1, then a 2x2 average pool) turns
  the 32x32x3 image into a 4x4x128 map. Each cell is one token: 16 tokens of 130
  dimensions.

## 2. Training and Evaluation Procedure

All runners default to backpropagation. `hibacaml.experiment.build_trainer`
builds the graph with `FeedforwardStateInit` and initializes its parameters from
`cfg.seed`. Backprop differentiates the training objective end to end.

### 2.1 Task lifecycle

For each task, `trainer.train_task(task)`:

1. selects a support at the task boundary if no support is set: Split-MNIST
   searches from T1 in the backprop Class-IL benchmark, Full-MNIST and Full-CIFAR-10 take the default support, and
   Split-CIFAR-10 sets the support beforehand;
2. runs the compiled learner update on each training batch;
3. masks inactive-column gradients inside that update using the dynamic support,
   then applies precision resistance (if enabled) and an installed write policy's
   gradient mask (Split-CIFAR-10);
4. applies the optimizer transition, optionally behind a global-norm gradient
   clip, then masks the updates too, because AdamW momentum and weight decay would
   otherwise still move inactive columns; an installed write policy masks and
   scales the updates, and after the parameters are applied it restores every
   protected value;
5. applies shell structural edits to active columns (Split-MNIST only);
6. performs demotion audits periodically (Split-MNIST only);
7. refreshes certificates every `cert_refresh_interval` updates. The Split-MNIST
   per-batch shell editor also refreshes them, as does the PC learner when building
   training clamps. Split-MNIST then runs any scheduled local one-swap audit;
8. at the end of each epoch, calls the runner's `on_epoch_end` hook (Split-CIFAR-10
   runs shell adaptation there) and then evaluates the validation split with the
   RNG restored afterwards;
9. freezes the task support as a `SupportSnapshot`;
10. evaluates all seen tasks under their saved supports. Split-MNIST Class-IL uses
    a validation completion hook here. Its mixed, routed test pass follows router
    acquisition. Other runners use the trainer’s supplied-support test completion.

`train_task` owns task-level setup and completion, `_train_epoch` owns epoch
aggregation and held-out evaluation, and `_train_batch` owns the per-update hook
order: gradient production, structural edits, step advancement, demotion audit,
composer reporting, certificate refresh, local maintenance.

### 2.2 Optional predictive coding

Set `LEARNING = "pc"` in the ordinary full or split MNIST runner to use predictive coding (PC).
For ten-way Split-MNIST with D20, keep the other Class-IL defaults and run
`python -m experiments.split_mnist --seed 0`. During training, the class and hierarchy targets
are held fixed while hidden states settle. The learner then updates weights using
local gradients. The parent-child and composer penalties contribute to both steps.
During evaluation, the model predicts from the image and control inputs with the
targets withheld. [Learner implementation](CODE_STRUCTURE.md#14-training)

### 2.3 Evaluation

Evaluation clamps the image, support mask, query and certificates. The trainer scores
predictions afterward using the class and hierarchy targets. The global hierarchy
target is the class target. The default mid-level targets also depend on the image’s
quadrant magnitudes. The routed Class-IL evaluator scores all ten global outputs
on MNIST and its ten-class variants and all 26 on EMNIST Letters.

The trainer reports fit, validation or test metrics according to the caller. Reporting
passes keep certificates fixed. Ordinary trainer evaluation advances the RNG once per
batch, including the default test completion. Epoch evaluation restores the saved RNG.
Split-MNIST Class-IL protects training state during validation completion and uses
evaluator-owned keys for mixed test prediction. Trainer reports include counts, a
confusion matrix over the configured outputs, per-class precision/recall, cross-entropy,
the composite loss and per-column composer use.

`HiBaCaMLTrainer` owns the evaluation request and its stateful effects. It
normalizes ordered supports, constructs single- or multi-support clamps, splits the
evaluation RNG once for each executed batch, and refreshes certificates on the first
loader batch only when requested. `pc.py` and `backprop.py` provide pure inference and
detailed-scoring functions, which `build_evaluation_programs` compiles into raw,
detailed and score-only programs; `shared.py` scores
an already-produced graph state and accumulates example-weighted metrics.

The Task-IL summaries compute equal-task mean accuracy and peak-to-current forgetting
from the saved-support test matrix. `mean_forgetting` averages over **all seen
tasks**, including the current task’s zero term. Support, phi and support-entropy
histories come from the trainer’s records. Split-MNIST also reports the best gain
among audited one-swap candidates. Split-CIFAR’s `continual_metrics` reports
acquisition, signed backward transfer from acquisition and peak-to-current forgetting
over **earlier tasks only**, for both validation and test.

## 3. Split-MNIST

The default is `PROTOCOL = "class_il"`, `LEARNING = "backprop"`, a deskewed extended-tangent router with 20 prototypes per support, and `SHELL_EDIT_MODE = SLOT_SWAP`. At T0 the backprop Class-IL benchmark installs nonshared columns (2, 3, 4) with default phi. It scores that choice once on current validation and stores it in the selector bank. T1 and later run the ordinary teacher. PC and Task-IL retain their searched first boundary. The router selects the support from the image at test time. Set `PROTOCOL = "task_il"` for the two-output protocol, which supports both backprop and PC. Both profiles activate two shared and three nonshared columns. Set `SHELL_EDIT_MODE = ROLE_RELABEL` to exchange logical tier labels during shell editing. [Support router](SUPPORT_ROUTER.md)

**Configuration.** The `default` preset (`HiBaCaMLConfig` and its nested configs)
plus the runner's `OVERRIDES`:

- seed: `0`
- input shape: `(28, 28, 1)`
- patch size: `(28, 28)` (runner override; one flattened token)
- number of tasks: `5`
- batch size: `1024` (runner override; config default `256`)
- validation fraction: `0.10` of each task's training examples
- epochs per task: `5`
- optimizer: AdamW with learning rate `0.001` and weight decay `0.05`
- columns: `20 = 2 shared + 15 adaptive + 3 reserve`; active nonshared: `3`
- shell dimensions: kernel `8`, tiers `(4, 6, 8)`, kernel depth `2`
- composer hidden dimension: `64`; composer top-k: `3`
- exact boundary shortlist: `8`
- static/neighbor support scoring batch sizes: `32` (runner override)
- audit data caps: `128` for the current-task validation batches and rollout fit
  batches. The worst-old audit takes up to 128 validation rows from the worst
  prior task. The mixed-old audit shares a budget of up to 128 rows across the
  prior tasks, drawing from their first validation batches in task order.
  Local-swap and demotion audits use the same default cap
- maintenance interval: `64`; demotion audit interval: `64`

Run `python -m experiments.split_mnist --seed 0`. The default five-task schedule makes 275 main optimizer updates. The summary counts the teacher’s discarded rollout updates separately.

**Class-IL.** After each task, the runner saves the trained checkpoint, fits the router on that task’s ordered fit images, and evaluates all seen test pairs in a fixed mixed order. It makes 30,320 seen-task predictions across the five boundaries, including all 10,000 test images at T4. Accuracy uses the graph’s predicted digit. Backprop computes ten-way negative log-likelihood (NLL) from the pooled logits plus the scaled composer correction. PC uses the pre-softmax scores consumed by the head in its final target-free settling step, or the initialized head scores when settling has zero steps. Boundary summaries include image-weighted and equal-pair metrics. The sequence measure averages the equal-pair results over T1–T4.

Backprop writes to `runs/SMNIST_classIL_seed<N>_<UTC>/` and measures forward transfer separately. PC writes to `runs/SMNIST_classIL_<UTC>/`. Both record the seed and learner in `run_summary.json` and write `task_summary.csv` and the trainer’s records. Each `task_<t>/` contains `checkpoints/hibacaml_checkpoint.pkl`, the matching `router_bank_<mode>.npz` and `test_predictions.npz`. The prediction file preserves original test row IDs, labels, support catalogue and owners, routing choices, margins, logits and predicted digits. If a whole nonshared tuple repeats, the runner retains the checkpoint and records an incomplete run.

**Task-IL.** `runs/SMNIST_taskIL_<UTC>/` contains the saved-support test matrix, per-task exports and checkpoints, final bundle and plots. Under backprop, an enabled router also writes `task_<t>/router_bank.npz` and reports routed versus supplied-support validation results using a zero query in both conditions.

### 3.1 Multi-dataset backprop benchmark

Each experiment file defines its own model overrides, router settings and boundary loop.
Change the settings in the file you launch. Checkpoint reload and metric definitions
are shared so results can be compared across experiments.

Set `DATASET` in `experiments/split_mnist_variants.py` to `fashion_mnist` (default), `kmnist` or `kannada_mnist`. Set `SCHEDULE` in `experiments/split_emnist.py` to `five_groups` (default) or `thirteen_pairs`. Use the commands in the opening table with the desired seed. Each invocation trains one fresh 20-column model with physical slot swaps and D20. The ordinary MNIST histories that searched T0 remain historical comparisons.

The data loader uses the Keras cache. One load supplies fit, validation and the reporting population in official row order. Fashion uses the Keras loader; KMNIST fetches the corrected NumPy archives from CODH, with a revision-pinned mirror of the same bytes for download failures; Kannada selects the main split in the versioned ZIP. EMNIST reads the four Letters IDX streams from the NIST binary archive, transposes the images once and converts labels to 0–25. The benchmark keeps the original MNIST normalization and applies deskew only on the router path. [Fashion-MNIST](https://keras.io/api/datasets/fashion_mnist/) · [KMNIST](https://github.com/rois-codh/kmnist) · [Kannada release](https://zenodo.org/records/3359691) · [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset)

The ten-class variants follow the original consecutive pairs and stratified 10% validation split. EMNIST partitions each letter before forming tasks, using the run seed and letter ID. The same seed therefore gives the same per-letter fit, validation and test rows in both schedules. Five groups cover A–E, F–J, K–O, P–T and U–Z. Thirteen pairs cover A/B through Y/Z. The full 26-class head competes from the first task. Compare T1/T3/T4 of the five-group schedule with T4/T9/T12 of the paired schedule on identical populations of 8,000, 16,000 and 20,800 test rows. Their boundary records include per-letter recall, with unseen letters left empty.

| Complete run | Main updates | Seen-task observations | Forward-transfer observations |
|---|---:|---:|---:|
| MNIST | 275 | 30,320 | 15,770 |
| Fashion, KMNIST, Kannada | 275 | 30,000 | 16,000 |
| EMNIST five groups | 570 | 60,800 | 33,600 |
| EMNIST thirteen pairs | 585 | 145,600 | 38,400 |

The 60 GPU runs on December 4–5, 2026 used JAX and jaxlib 0.10.1. The repository currently pins both packages to 0.11.0. [Dependency versions](../requirements.txt)

The summary identifies the dataset, canonical array fingerprints, ordered class groups, fit and validation row digests, and the fully evaluated horizon. Boundary records give installed supports, reused column IDs and learned-class count. An individual column may serve several tasks. Repeating a whole tuple ends the run with its terminal checkpoint and earlier completed banks available.

Accuracy and NLL use all global classes. The task macro gives each seen group equal weight, including the six-letter final group in five-group EMNIST. Backward transfer is the signed difference from acquisition, averaged over old groups. Forgetting uses each old group’s best previous accuracy and reports both mean and worst drop. To measure forward transfer, the initial model scores each future group on the fixed T0 support. The preceding checkpoint scores the same rows through its existing D20 bank just before the group is acquired. The summary stores correct counts, population sizes and the difference in percentage points, with inference work counted separately. Neither observation updates training. At each boundary, the newest-class capture rate counts previously correct old images now predicted as a class of the latest task, divided by all previously correct old images matched by original row ID.

## 4. Full-MNIST

A static capacity control: one ten-class task on a fixed bank of columns, with no
support search, structural editing or continual-learning pressure. It establishes
what each learner can represent before any forgetting is attributable.

**Configuration.** `experiments/mnist.py` declares the protocol over the same
20-column graph:

- seed: `0`; batch size: `256`; epochs: `5`;
- one ten-class task with `task_local_heads=False` and `num_tasks=1`;
- patch size: `(7, 7)` (16 tokens of 51 dimensions);
- active columns: 2 shared plus all 15 adaptive columns (`BANK = 17`);
- inactive reserve columns: `(17, 18, 19)`;
- `topk_nonshared=15`, giving `active_support_size=17`;
- column-logit and active-feature aggregation scale: `1/17`;
- composer top-k setting: `3`;
- exact search, structural edits, precision resistance, demotion audits, and
  selector-state writes: disabled.

The bank size is the runner's one architectural knob. `BANK` derives
`adaptive_count = BANK - 2`, `reserve_count = 20 - BANK`, and
`topk_nonshared = adaptive_count`, so `BANK=17` leaves columns `(17, 18, 19)` in
reserve while `BANK=20` puts every column in the bank at aggregation scale `1/20`.
The two layouts have the same 210 nodes and parameter shapes. Their aggregation
scales and active column sets differ. The runner checks that the saved support
contains every adaptive column and leaves all reserve columns inactive.

`pooled_logits` and `active_feature_summary` keep their 20 gated input edges, but
their aggregation scale is the true bank mean `1/17` rather than the Split-MNIST
`1/5`. The default support path inside `train_task` selects adaptive columns 2
through 16; the runner asserts that support, derived from `topk_nonshared` and
`active_support_size`.

At batch size 256 and five epochs, the 54,000-example fit split produces 211
updates per epoch and 1,055 in total. The runner records expected and completed
counts and fails rather than accept a shortened run. Epoch loss means are weighted
by actual batch size, including partial batches.

**Running.** Set `LEARNING` and `BANK` at the top of `experiments/mnist.py`, then run
`python -m experiments.mnist`.

**Outputs.** `runs/MNIST_<UTC>/` contains
`run_summary.json`, `task_summary.csv`, `events.jsonl`, `heartbeat.json`,
`task_summaries.json`, the `task_0/` and `final/` bundles, a checkpoint, and
`plots/` (learning curve, test confusion matrix, composer usage). The summary records the learner, bank size, and seed.

## 5. Full-CIFAR-10

A static capacity control for CIFAR-10: one ten-class task on a fixed layout of
4 shared + 5 adaptive columns, all active, with the other 31 columns held inactive
in reserve. The stem, composer and active columns train throughout. Support masking
protects the reserve columns, and certificates refresh on schedule.

**Configuration.** The `cifar` preset plus the runner's `OVERRIDES`:

- input `32 x 32 x 3`; convolutional stem as in section 1.4 (16 tokens of 130
  dimensions);
- columns: `40 = 4 shared + 5 adaptive + 31 reserve`; all 9 active;
- shell dimensions: kernel `32`, tiers `(10, 20, 30)`, kernel depth `3`;
- shared-column K inputs: `dense`;
- composer top-k: `3`;
- optimizer: AdamW with learning rate `3e-4` and weight decay `0.05`, behind a
  global-norm gradient clip of `1.0`;
- batch size `256`, evaluation batch `500`, `60` epochs;
- fit/validation split `45,000 / 5,000`, augmentation on;
- support search, shell adaptation, precision resistance and demotion audits: off.

One epoch is 175 updates, 10,500 in total. At the end the runner checks the update,
optimizer-step and parameter-revision counts, the support, that every reserve
column is byte-identical to its initialization, and that the composer selected at
most three columns on the test split.

**Running.** `python -m experiments.cifar --seed 0` (`--seed` also sets the
fit/validation split).

**Outputs.** `runs/CIFAR_<UTC>/` contains `run_summary.json`
(architecture and parameter count, runtime identity, schedule and counts, per-epoch
validation, final validation and test metrics), `task_summary.csv`, `events.jsonl`,
`heartbeat.json`, `task_summaries.json` and `plots/` (learning curve, test confusion
matrix, composer usage).

## 6. Split-CIFAR-10

Split-CIFAR trains the five class pairs in sequence with task-local labels and a
two-output readout. Under the default policy T0 allocates fresh columns. From T1,
the teacher can adopt one previously trained column, and structural rounds run
from the epoch hook. The write policy freezes the stem, the composer’s feature
and output maps, and the kernels and feature pools of shared or reused columns.
The remaining shared and reused shell units learn at tier-specific rates.
[Restricted reuse and shell adaptation](COLUMN_REUSE_AND_SHELL_ADAPTATION.md)

**Configuration.** The `cifar` preset plus the runner's `OVERRIDES`:

- input `32 x 32 x 3`; convolutional stem as in section 1.4;
- columns: `40 = 3 shared + 31 adaptive + 6 reserve`; 4 nonshared active per task;
- shell dimensions: kernel `32`, tiers `(10, 20, 30)`, kernel depth `3`;
- shared-column K inputs: `kernel-only` (shared kernel units read only kernel
  coordinates);
- composer top-k: `3`;
- optimizer: AdamW with learning rate `3e-4` and weight decay `0.05`, behind a
  global-norm gradient clip of `1.0`, with per-epoch clipping statistics recorded;
- batch size `256`, evaluation batch `500`, `30` epochs per task;
- per task: 9,000 fit / 1,000 validation / 2,000 test images, augmentation on;
- the CIFAR preset disables the generic exact search, per-batch shell edits,
  gradient precision resistance and MNIST demotion audits. The restricted teacher
  and epoch-scheduled CIFAR shell controller are enabled in the default run.

One epoch is 35 updates, so each task trains for 1,050 updates and the sequence for
5,250. Restricted column reuse adds at most 1,680 discarded trial updates on
isolated model copies (35 per trial), so a run performs at most 6,930 optimizer
updates. Shell adaptation adds none.

**Settings.** The settings block at the top of `experiments/split_cifar.py` selects
the condition:

| `SUPPORT_POLICY` | `STRUCTURE` | `PROMOTIONS` | Condition label | Meaning |
|---|---|---|---|---|
| `restricted_reuse` | `on` | `on` | `full` | The full method (default) |
| `restricted_reuse` | `on` | `off` | `no_promotions` | Inhibition and pruning remain eligible. Promotion nominations are recorded as shadows. |
| `restricted_reuse` | `off` | any | `no_shell_adaptation` | Reuse trials and scheduled structural observations, with zero structural installs |
| `fixed_fresh` | `off` | any | `fresh_only` | Lowest-index fresh columns, zero reuse trials, and the same observation-only rounds |
| `replay` | any | any | `replay` | Install the supports recorded in `REPLAY_SOURCE`, a previous `run_summary.json` |

Other valid combinations run and are labelled `custom`. `STRUCTURE = "off"`
overrides `PROMOTIONS`; the summary records both the requested and the effective
setting. `SHELL_EDIT_MODE = ROLE_RELABEL` is the default. `SLOT_SWAP` selects
physical exchanges. Both use the `full` condition label when restricted reuse,
structure and promotions are on, so read `promotion_representation` to distinguish
them. Replay validates the recorded allocations before training and skips support
trials.

**Running.** `python -m experiments.split_cifar --seed 0`. The seed sets model
initialization and every task's data, trial and bootstrap streams.

**Checks.** After every task the runner requires: exact update, optimizer-step,
parameter-revision (updates plus installed parameter edits) and role-revision
(installed label exchanges) counts; saved supports equal to the committed
allocation; no column outside the task's support changed; every protected
parameter byte-identical to its reference; finite model state and results; and at
most three columns selected by the composer. Any violation stops the run with an
`IntegrityError` naming what changed. At the end it checks the number of
shell-adaptation rounds and the trial-update bound.

**Outputs.** The runner publishes its summary and tables after each completed task
under `runs/SCIFAR_taskIL_<UTC>/` and writes the plots at the end:

- `run_summary.json`: `status` (`running`, then `complete`, or `prefix_complete` for a Python-requested prefix), the condition and
  settings, runtime identity, architecture and parameter count, schedule, the test
  and validation accuracy matrices, mean seen accuracy, forgetting, continual
  metrics, and per-task boundary reports and counts. `support_selection` records
  the allocations and update accounting. Trial results and bootstrap margins apply
  to restricted-reuse decisions after T0. `structural_control` records the rounds,
  proposals, promotion nominations and outcomes, harm ledger and activity counts.
  Physical-swap mode also records its installed patch count;
- `task_summary.csv`: one row per task;
- `clipping_epoch_summaries.csv`: gradient-norm and clipping statistics per epoch;
- `events.jsonl`, `heartbeat.json`, `task_summaries.json`;
- `plots/`: accuracy/forgetting curves and the chosen-support table.

Full- and Split-CIFAR return the live trainer to Python callers. Its
`completion_reports` retains the last completion pass’s per-example test arrays.
The published CIFAR boundary reports contain aggregate metrics. To replay a
Split-CIFAR allocation, point `REPLAY_SOURCE` at a run summary.

## 7. Reference Results

These are observed seed-0 GPU runs. Split-MNIST Task-IL and Split-CIFAR use
supplied supports for the test metrics below. The Class-IL headline is ten-way
image-routed accuracy over all 10,000 test images. Class-IL retention varies
across training seeds.

| Runner | Result |
|---|---|
| Split-MNIST Class-IL (Dec 1, searched T0, backprop, D20, physical swaps) | 9,600/10,000 correct, test NLL 0.296983, sequence macro accuracy 97.3109% |
| Split-MNIST Task-IL (Nov 14, backprop) | Final mean test accuracy 98.37%, peak-to-current forgetting averaged over all five tasks 0.67 pp |
| Full-MNIST (backprop, bank 17) | Test accuracy 97.40% (cross-entropy 0.082), validation accuracy 97.37% |
| Full-CIFAR-10 (Nov 14, R6) | Test accuracy 82.16% (cross-entropy 0.511), validation accuracy 81.98% |
| Split-CIFAR-10 (Dec 1, full method, role relabelling) | Final mean test accuracy 89.91%, validation accuracy 89.82%, mean old-task test forgetting 0.150 pp |
| Split-CIFAR-10 (Nov 14, same protocol) | Final mean test accuracy 89.99%, validation accuracy 89.90%, mean old-task test forgetting 0.175 pp |

The Nov 23 Split-MNIST Class-IL reference also finished at 9,600/10,000 correct,
with test NLL 0.297542. The Dec 1 Split-CIFAR run adopted column 11 at T3,
executed 1,645 trial updates and installed 280 label exchanges and seven
inhibition patches. The Nov 14 run chose fresh at every boundary, used 1,680
trial updates and installed 252 label exchanges and six inhibition patches.
Both CIFAR runs completed 5,250 main updates and 23 structural rounds. Neither
produced a prune proposal. These counts describe the recorded histories.
