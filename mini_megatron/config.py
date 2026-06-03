# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(kw_only=True)
class Qwen36ModelConfig:
    """Qwen3.6-style causal language model configuration skeleton.

    Tutorial chapter: 1. Config and recipe.
    Reading route: `src/megatron/bridge/training/config.py`.
    """

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    num_experts: int
    num_experts_per_tok: int
    max_position_embeddings: int
    hf_model_id: str = "Qwen/Qwen3.6-35B-A3B"
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_word_embeddings: bool = False
    moe_layer_frequency: int = 1
    router_aux_loss_coef: float = 0.0

    def __post_init__(self) -> None:
        """Validate shape constraints after construction."""
        self.validate()

    @property
    def head_dim(self) -> int:
        """Return per-head hidden dimension."""
        raise NotImplementedError("Chapter 1 TODO: compute hidden_size // num_attention_heads.")

    def validate(self) -> None:
        """Validate model-parallel relevant shape constraints."""
        raise NotImplementedError("Chapter 1 TODO: validate GQA, MoE, RoPE, and sequence-length constraints.")


@dataclass(kw_only=True)
class TrainConfig:
    """Training loop settings skeleton."""

    train_iters: int
    micro_batch_size: int
    global_batch_size: int
    max_lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_iters: int = 10
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    log_interval: int = 1
    save_interval: int = 100
    eval_interval: int = 0
    dtype: str = "bf16"
    seed: int = 1234
    save_dir: str = "mini_experiments/qwen36_tiny/checkpoints"

    def __post_init__(self) -> None:
        """Validate train settings after construction."""
        self.validate()

    def validate(self) -> None:
        """Validate core batch and optimization settings."""
        raise NotImplementedError("Chapter 1 TODO: validate iterations, batch sizes, warmup, and dtype.")


@dataclass(kw_only=True)
class DataConfig:
    """Dataset settings for mock-token or JSONL-token training skeleton."""

    seq_length: int
    vocab_size: int
    dataset_path: str | None = None
    mock_num_samples: int = 8192
    num_workers: int = 0
    pin_memory: bool = True

    def __post_init__(self) -> None:
        """Validate data settings after construction."""
        self.validate()

    def validate(self) -> None:
        """Validate data settings."""
        raise NotImplementedError("Chapter 1 TODO: validate sequence length, vocab size, sample count, and path.")


@dataclass(kw_only=True)
class DistributedConfig:
    """Distributed runtime settings skeleton."""

    backend: str = "nccl"
    init_method: str = "env://"
    ddp: bool = True
    destroy_process_group_on_exit: bool = True


@dataclass(kw_only=True)
class ConfigContainer:
    """Top-level mini training configuration skeleton."""

    model: Qwen36ModelConfig
    train: TrainConfig
    data: DataConfig
    distributed: DistributedConfig = field(default_factory=DistributedConfig)

    def __post_init__(self) -> None:
        """Validate cross-section constraints after construction."""
        self.validate()

    def validate(self) -> None:
        """Validate cross-section constraints."""
        raise NotImplementedError("Chapter 1 TODO: validate model/data alignment and batch divisibility.")

    def gradient_accumulation_steps(self, world_size: int) -> int:
        """Return the number of microbatches accumulated per optimizer step.

        Args:
            world_size: Number of data-parallel workers.

        Returns:
            Positive gradient accumulation count.
        """
        raise NotImplementedError("Chapter 1 TODO: compute global_batch / (micro_batch * world_size).")
