# Support router

The backprop Class-IL benchmark fixes the first nonshared support and the teacher chooses subsequent training supports. At inference, the **support router** selects one of the saved sets of nonshared columns from the input alone. The runner adds the always-active shared columns. The router is a reusable component for MNIST grayscale and CIFAR RGB inputs. Split-MNIST integrates it for Class-IL with either learner and for optional Task-IL validation with backprop. The MNIST variants and EMNIST Letters runners each build and acquire their own D20 bank.

## Shared component

A `RouterProfile` defines how to encode an input, which small changes to allow when matching it to a centroid (its tangent directions and bounds), how many centroids to store per support, and the fitting seed sequence. The encoder and tangent basis must use the same feature coordinates. For a CIFAR pixel profile, the existing `image_tangents` helper accepts a 32×32×3 shape and per-channel normalized background values. Choosing the CIFAR profile and attaching it to a training boundary are future integration decisions. [Router and profile API](../hibacaml/control/router.py) · [CIFAR preprocessing](../hibacaml/data/cifar.py)

`Router.acquire()` fits Euclidean k-means on the current task’s encoded fit inputs and associates the centroids with its final nonshared support. Both MNIST profiles use this fitting rule. A live bank appends one entry per distinct support tuple in acquisition order. Different entries may share a column. For a support tuple it already holds, `acquire()` fits nothing and returns the boundary that first acquired it; otherwise it returns `None`. `Router.load(path, profile=..., history=...)` restores the saved entries in acquisition order for inference.

`Router.route()` scores each support by its closest centroid under bounded tangent distance, then picks the smallest score. Returned `choices` index the **lexicographically sorted** `catalogue`. Among tied minima, the first tuple wins. For the two lowest support scores `d1` and `d2`, the reported margin is `(d2 - d1) / max(d2, 1e-12)`. It is NaN with a single support. The predictor uses the selected tuple directly.

## Split-MNIST integration

Each task fits `PROTOTYPES_PER_SUPPORT` centroids (default 20) on all current fit images pooled across its class group. For prediction, the classifier receives the **original normalized image**, the three selected nonshared columns plus two shared columns, their saved certificates, and an all-zero composer query. Only the router’s view of the image is deskewed under the default profile. [MNIST profiles](../hibacaml/data/mnist.py)

Run `python -m experiments.split_mnist --seed 0` on GPU with JIT enabled. Set `ROUTER_MODE` to `DESKEWED_EXTENDED_TANGENT` or `SHIFT_ROTATION_TANGENT` at the top of the runner. Both allow centroid shifts of ±1 pixel and rotations of ±10°. The deskewed profile also allows scale and shear coefficients of ±0.10 and thickness of ±0.5. The fit seed is `[run_seed, history_index, 0, 1, task_id]`, where `history_index` is 0 for flattened tokens and 1 for 7×7 patch tokens. In either layout the router sees the whole digit image. [MNIST profile definitions](../hibacaml/data/mnist.py)

The Class-IL default uses a zero composer query throughout training. At each boundary the runner saves the checkpoint and cumulative `router_bank_<mode>.npz`, then predicts all seen test digits in mixed order. It groups images by selected tuple and restores their input order in `test_predictions.npz`. The summary contains the routed accuracy and NLL matrices, retention, and final ten-digit confusion matrix. [Split-MNIST runner](../experiments/split_mnist.py)

For image-only prediction, let `run_root` be a trusted Class-IL run directory and `raw_images` a uint8 batch shaped `(N, 28, 28)` or `(N, 28, 28, 1)`. The loader selects the saved learner from `protocol.learning`. Older runs without the field load as backprop. This example loads the fifth boundary.

```python
import jax
from experiments.split_mnist import load_routed_model, predict_routed

trainer, bank = load_routed_model(run_root, boundary=4)
probabilities, routing = predict_routed(trainer, bank, raw_images, jax.random.PRNGKey(0))
classes = probabilities.argmax(axis=1)
```

With `PROTOCOL = "task_il"`, the headline test matrix uses each task’s saved support and its original query. Backprop can additionally compare routed and supplied supports on **validation**, using a zero query for both. This observer saves `task_<t>/router_bank.npz`. Setting `ROUTER_MODE = None` disables it in Task-IL, and PC bypasses it.

## Split-MNIST validation findings

The five-way research comparison used two seed-0 Task-IL histories, one using a flattened image token and one using 7×7 patches (patch7). Accuracy here is the binary digit-pair answer under the routed support. R1 is the approach carried into the production runner.

| Candidate | Split-MNIST finding | Inspiration |
|---|---|---|
| R1 · Nearest pixel prototype | Led the five approaches on sequence accuracy for both histories. | [S-Prompts](https://papers.nips.cc/paper_files/paper/2022/hash/25886d7a7cf4e33fd44072a0cd81bf30-Abstract-Conference.html) |
| R2 · Highest fitted density | An image could have much higher likelihood under the wrong support’s density model. | [Deep Streaming LDA](https://arxiv.org/abs/1909.01520) and [CN-DPM](https://arxiv.org/abs/2001.00689) |
| R3 · Lowest reconstruction error | Helped on fours and struggled on zeros. Consulting R3 when R1 was unsure remained a candidate. Always fusing their scores gave no consistent sequence gain. | [Expert Gate](https://arxiv.org/abs/1611.06194) |
| R4 · Lowest binary output entropy | The classifier could be confidently wrong under a candidate support, so the lowest entropy often picked the wrong columns. | [Supermasks in Superposition](https://proceedings.neurips.cc/paper/2020/hash/ad1f8bb9b51f023cdc80cf94bb615aa9-Abstract.html) |
| R5 · R1 shortlist, R4 decision | R1’s top two usually included the image’s own support, but entropy often chose the other one. | Our combination of R1 and R4 |

Holding the same ten centroids per support fixed, we compared squared Euclidean, cosine, and bounded one-sided tangent distance. Cosine gave no consistent improvement. Allowing the centroid to shift by up to one pixel along each axis and rotate by up to 10° led at every boundary with a support choice in both histories. At T4, the number of 4/5 images sent to the 8/9 support fell from 122 to 85 on flattened inputs and from 72 to 42 on patch7.

## Why Split-MNIST defaults to deskewed extended tangents

On validation, deskewing together with extra tangents for scale, shear, and stroke thickness improved routing on both histories. The study tested these changes together. Raising the centroid count from 20 to 50 gained 0.15–0.22 percentage points in sequence accuracy at about 2.6× the CPU routing time. That tradeoff favored **deskewed extended tangent** at 20 centroids (historical D20). It subsequently passed the held-out routing criteria on both frozen Task-IL histories. **Shift and rotation tangent** at 20 centroids (T20) is the faster control. The ten-way Class-IL results are reported separately in the [experiment guide](EXPERIMENTS.md#7-reference-results).
