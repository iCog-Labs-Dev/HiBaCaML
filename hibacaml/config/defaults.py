"""Default configs for the FabricPC-native HiBaCaML subsystem."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Dict, Tuple

from hibacaml.types import PhiLike


@dataclass(frozen=True)
class ColumnPoolConfig:
    """Column pool partition and dimensions."""

    total_columns: int = 20
    shared_count: int = 2
    adaptive_count: int = 15
    reserve_count: int = 3
    topk_nonshared: int = 3
    memory_dim: int = 8
    shell_sizes: Tuple[int, int, int] = (4, 6, 8)
    kernel_depth: int = 2

    @property
    def shared_indices(self) -> Tuple[int, ...]:
        return tuple(range(self.shared_count))

    @property
    def adaptive_indices(self) -> Tuple[int, ...]:
        start = self.shared_count
        end = start + self.adaptive_count
        return tuple(range(start, end))

    @property
    def reserve_indices(self) -> Tuple[int, ...]:
        start = self.shared_count + self.adaptive_count
        end = start + self.reserve_count
        return tuple(range(start, end))

    @property
    def active_support_size(self) -> int:
        return self.shared_count + self.topk_nonshared

    @property
    def shell_output_dim(self) -> int:
        return self.memory_dim + sum(self.shell_sizes)


@dataclass(frozen=True)
class PhiConfig(PhiLike):
    """Low-dimensional shell controller values."""

    outer_quantile: float = 0.18
    middle_quantile: float = 0.08
    replacement_margin_base: float = 0.08
    demotion_min_role_gain: float = 0.02


@dataclass(frozen=True)
class HierarchyConfig:
    """Auxiliary hierarchy head settings."""

    mid_targets: int = 4
    mid_loss_weight: float = 0.06
    global_loss_weight: float = 0.03
    parent_child_loss_weight: float = 0.04


@dataclass(frozen=True)
class ComposerConfig:
    """Composer (column-mixing gate) settings."""

    hidden_dim: int = 64
    query_dim: int = 5
    cert_dim: int = 10
    scale: float = 0.42
    gate_temp: float = 0.52
    prior_logit_scale: float = 0.68
    prior_mix_scale: float = 0.16
    residual_gate_scale: float = 2.35
    prior_kl_weight: float = 0.0008
    gate_entropy_ceiling_frac: float = 0.52
    gate_entropy_ceiling_weight: float = 0.009
    query_score_scale: float = 1.0
    gate_dev_floor: float = 0.14
    gate_dev_weight: float = 0.005
    topk: int = 3


@dataclass(frozen=True)
class ExactSearchConfig:
    """Boundary and local support search settings."""

    enable_exact_search: bool = True
    enable_structural_edits: bool = True
    boundary_current_data_batch_size: int | None = None
    rollout_train_data_batch_size: int | None = None
    boundary_worst_old_data_batch_size: int | None = None
    boundary_mixed_old_data_batch_size: int | None = None
    local_swap_audit_data_batch_size: int | None = None
    demotion_audit_data_batch_size: int | None = None
    boundary_current_batches: int = 2
    boundary_old_batches: int = 2
    boundary_rollout_steps: int = 4
    boundary_shortlist: int = 8
    static_support_batch_size: int = 8
    neighbor_support_batch_size: int = 8
    exact_old_worst_weight: float = 1.0
    exact_old_mix_weight: float = 0.5
    switch_penalty: float = 0.015
    controller_l1_penalty: float = 0.01
    local_swap_margin: float = 0.005
    maintenance_interval: int = 64
    certificate_support_weight: float = 0.0
    support_posterior_temperature: float = 1.0
    reserve_saturation_threshold: float = 0.85
    reserve_entropy_threshold: float = 5.5
    reserve_top1_prob_threshold: float = 0.10
    enable_precision_update_resistance: bool = True
    precision_update_strength: float = 4.0
    precision_update_floor: float = 0.20
    enable_demotion_swap_audit: bool = True
    demotion_audit_interval: int = 64
    demotion_audit_max_candidates: int = 8
    demotion_swap_margin: float = 0.005
    # Effective precision below which inhibition alone cannot push a unit.
    inhibition_precision_floor: float = 0.25
    outer_quantile_bounds: Tuple[float, float] = (0.05, 0.30)
    middle_quantile_bounds: Tuple[float, float] = (0.02, 0.15)
    replacement_margin_bounds: Tuple[float, float] = (0.04, 0.18)
    demotion_gain_bounds: Tuple[float, float] = (0.005, 0.08)
    semantic_targets: Tuple[float, float, float] = (1.0, 0.90, 0.66)
    log_semantic_penalty: bool = True

    # replay reselection knobs.
    replay_topk: int = 8
    replay_overlap_floor: float = 0.34
    replay_overlap_penalty_alpha: float = 0.02
    replay_jump_penalty_beta: float = 0.01
    replay_history_penalty_gamma: float = 0.015
    replay_history_window: int = 2
    replay_min_gain_over_original: float = 0.005
    replay_min_gain_over_local: float = 0.002
    prefer_high_overlap_tiebreak: bool = True


@dataclass(frozen=True)
class StemConfig:
    """Convolutional stem in front of the columns (CIFAR)."""

    channels: Tuple[int, ...] = (32, 64, 64, 128, 128)
    strides: Tuple[int, ...] = (1, 2, 1, 2, 1)
    kernel_size: Tuple[int, int] = (3, 3)
    pool_window: Tuple[int, int] = (2, 2)       # average pool over the last conv map


@dataclass(frozen=True)
class ReportingConfig:
    """Export and checkpoint settings."""

    experiment_root: str = "runs"
    selector_state_root: str | None = None
    write_selector_state: bool = True
    log_gradient_clipping: bool = False             # instrumented clip state (changes the opt_state layout)
    checkpoint_filename: str = "hibacaml_checkpoint.pkl"
    selector_bank_filename: str = "bank.pkl"
    selector_bank_metadata_filename: str = "bank_metadata.json"


@dataclass(frozen=True)
class HiBaCaMLConfig:
    """Top-level subsystem configuration."""

    mode: str = "default"
    seed: int = 0
    input_shape: Tuple[int, int, int] = (28, 28, 1)
    patch_size: Tuple[int, int] = (7, 7)
    patch_coord_dim: int = 2
    task_local_heads: bool = True
    num_tasks: int = 5
    batch_size: int = 256
    epochs_per_task: int = 5
    infer_steps: int = 16
    eta_infer: float = 0.05
    optimizer_lr: float = 0.001
    weight_decay: float = 0.05
    grad_clip_norm: float | None = None             # global-norm clip before AdamW; None disables
    cert_refresh_interval: int = 32
    train_batches_limit: int | None = None
    test_batches_limit: int | None = None
    column_pool: ColumnPoolConfig = field(default_factory=ColumnPoolConfig)
    phi: PhiConfig = field(default_factory=PhiConfig)
    hierarchy: HierarchyConfig = field(default_factory=HierarchyConfig)
    stem: StemConfig | None = None                  # None: raw patch tokens (MNIST)
    composer: ComposerConfig = field(default_factory=ComposerConfig)
    exact_search: ExactSearchConfig = field(default_factory=ExactSearchConfig)
    reporting: ReportingConfig = field(default_factory=ReportingConfig)
    global_classes: int = 10

    @property
    def output_dim(self) -> int:
        return 2 if self.task_local_heads else self.global_classes

    @property
    def token_grid(self) -> Tuple[int, int]:
        """Token rows and columns: pooled stem cells with a stem, image patches otherwise."""
        h, w, _ = self.input_shape
        if self.stem is None:
            ph, pw = self.patch_size
            return h // ph, w // pw
        stride = math.prod(self.stem.strides)
        pool_h, pool_w = self.stem.pool_window
        if h % (stride * pool_h) or w % (stride * pool_w):
            raise ValueError(
                f"input {h}x{w} is not divisible by stem stride {stride} times pool "
                f"{self.stem.pool_window}"
            )
        return h // (stride * pool_h), w // (stride * pool_w)

    @property
    def num_patches(self) -> int:
        rows, cols = self.token_grid
        return rows * cols

    @property
    def patch_token_dim(self) -> int:
        if self.stem is not None:
            return self.stem.channels[-1] + self.patch_coord_dim
        ph, pw = self.patch_size
        return ph * pw * self.input_shape[2] + self.patch_coord_dim

    @property
    def tokenizer_patch_size(self) -> Tuple[int, int]:
        """Each pooled stem cell is one token; without a stem, tokens are image patches."""
        return (1, 1) if self.stem is not None else self.patch_size

    @property
    def composer_cert_dim(self) -> int:
        return self.composer.cert_dim

    @property
    def support_vector_dim(self) -> int:
        return self.column_pool.total_columns

    def to_dict(self) -> Dict[str, object]:
        values = asdict(self)
        if self.global_classes == 10:  # Preserve the historical ten-class config format.
            del values["global_classes"]
        return values

    def experiment_root_path(self) -> Path:
        return Path(self.reporting.experiment_root)

    def selector_state_path(self) -> Path:
        if self.reporting.selector_state_root is None:
            return self.experiment_root_path() / "selector_state"
        return Path(self.reporting.selector_state_root)


def make_hibacaml_config(mode: str = "default") -> HiBaCaMLConfig:
    """Construct a HiBaCaML config for the given mode."""
    if mode == "default":
        return HiBaCaMLConfig(
            mode=mode,
            exact_search=ExactSearchConfig(
                certificate_support_weight=0.05,
            ),
        )

    if mode == "cifar":
        # Shared by both CIFAR runners; each runner sets its own column partition.
        return HiBaCaMLConfig(
            mode=mode,
            input_shape=(32, 32, 3),
            stem=StemConfig(),
            column_pool=ColumnPoolConfig(
                total_columns=40,
                shared_count=3,
                adaptive_count=31,
                reserve_count=6,
                topk_nonshared=4,
                memory_dim=32,
                shell_sizes=(10, 20, 30),
                kernel_depth=3,
            ),
            optimizer_lr=3e-4,
            grad_clip_norm=1.0,
            exact_search=ExactSearchConfig(
                enable_exact_search=False,
                enable_structural_edits=False,
                enable_precision_update_resistance=False,
                enable_demotion_swap_audit=False,
                certificate_support_weight=0.05,
            ),
            reporting=ReportingConfig(write_selector_state=False),
        )

    raise ValueError(f"Unsupported HiBaCaML config mode: {mode}")


def override(cfg, **kwargs):
    """ Return a copy of cfg with the given fields replaced. """
    top, nested = {}, {}
    for key, value in kwargs.items():
        if "__" in key:
            section, field_name = key.split("__", 1)
            nested.setdefault(section, {})[field_name] = value
        else:
            top[key] = value
    for section, fields in nested.items():
        top[section] = replace(getattr(cfg, section), **fields)
    return replace(cfg, **top)
