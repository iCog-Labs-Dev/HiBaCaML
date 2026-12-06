# HiBaCaML Implementation Details

The implementation documentation is split by the question it answers:

| Document | Read it for |
|---|---|
| [ALGORITHM.md](ALGORITHM.md) | What the method does and how it maps to the HiBaCaML/ColBa papers: columns and shells, certificates, the composer and hierarchy losses, the MNIST support controller, the CIFAR-10 mechanisms, deviations from the papers, and pseudocode. |
| [CODE_STRUCTURE.md](CODE_STRUCTURE.md) | Module responsibilities, the order of operations in one training update, runner dispatch, and the backprop and predictive-coding learners. |
| [EXPERIMENTS.md](EXPERIMENTS.md) | The MNIST-family and CIFAR runners: data, configuration, how to run them, what they write, and reference results. |
| [COLUMN_REUSE_AND_SHELL_ADAPTATION.md](COLUMN_REUSE_AND_SHELL_ADAPTATION.md) | The Split-CIFAR-10 controllers in full: exact write protection, restricted column reuse at task boundaries, and audited shell adaptation during training. |
| [SUPPORT_ROUTER.md](SUPPORT_ROUTER.md) | How the shared router selects a saved support from an image, and how to configure and reload it in Split-MNIST. |

## Running the experiments

```bash
pip install -r requirements.txt
python -m experiments.split_mnist --seed 0        # Split-MNIST Class-IL (GPU, JIT enabled)
python -m experiments.split_mnist_variants --seed 0  # Fashion-MNIST by default (GPU, JIT enabled)
python -m experiments.split_emnist --seed 0       # EMNIST Letters, five groups by default (GPU, JIT enabled)
python -m experiments.mnist                       # Full-MNIST
python -m experiments.cifar --seed 0              # Full-CIFAR-10 (GPU, JIT enabled)
python -m experiments.split_cifar --seed 0        # Split-CIFAR-10 Task-IL (GPU, JIT enabled)
```

Each invocation creates a timestamped directory under `runs/`. Full-MNIST reads its seed and learner from its file settings. The other five entry points accept `--seed` (default 0). Set `DATASET` in the variants runner or `SCHEDULE` in the Letters runner to change its condition. [Benchmark settings](EXPERIMENTS.md#31-multi-dataset-backprop-benchmark)

- **Split-MNIST** defaults to ten-way Class-IL with flattened inputs, backprop and physical shell swaps. Its first task uses nonshared columns (2, 3, 4) and default `phi`. The teacher searches from T1 onward. At inference a deskewed extended-tangent router with 20 prototypes per support selects columns from the image alone. Each boundary saves a paired checkpoint and router bank. Set `PROTOCOL = "task_il"` for supplied-support binary testing with backprop or predictive coding. [Router settings and reload example](SUPPORT_ROUTER.md)
- **Split-CIFAR** uses binary Task-IL with supplied supports at test time. Its default trains with restricted reuse, structural edits and promotions enabled, and role relabelling. Each continual runner exposes `SHELL_EDIT_MODE` in its settings block. [CIFAR controls](COLUMN_REUSE_AND_SHELL_ADAPTATION.md)
