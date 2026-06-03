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

import logging
from typing import Any

import torch
from torch import nn

from mini_megatron.config import ConfigContainer
from mini_megatron.distributed import DistributedContext


logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Seed Python and PyTorch RNGs."""
    raise NotImplementedError("Chapter 7 TODO: seed Python, torch CPU, and torch CUDA RNGs.")


def _autocast_context(device: str, dtype: str):
    """Return a CUDA autocast context or a no-op context."""
    raise NotImplementedError("Chapter 7 TODO: use nullcontext for CPU/fp32 and torch.autocast for bf16/fp16.")


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """Move a batch dictionary to the selected device."""
    raise NotImplementedError("Chapter 7 TODO: move every tensor to device with non_blocking=True.")


def _unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying model when wrapped by DDP."""
    raise NotImplementedError("Chapter 7 TODO: return model.module when present.")


def save_checkpoint(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    cfg: ConfigContainer,
    ctx: DistributedContext,
) -> None:
    """Save a compact single-rank checkpoint on rank 0."""
    raise NotImplementedError("Chapter 7 TODO: save model/optimizer/config state on rank 0.")


def build_model(cfg: ConfigContainer, device: torch.device) -> nn.Module:
    """Build the Qwen3.6 mini model on the requested device."""
    raise NotImplementedError("Chapter 7 TODO: construct Qwen36ForCausalLM and move it to device.")


def maybe_wrap_ddp(model: nn.Module, cfg: ConfigContainer, ctx: DistributedContext) -> nn.Module:
    """Wrap model in PyTorch DDP when distributed training is active."""
    raise NotImplementedError("Chapter 7 TODO: wrap with DistributedDataParallel when cfg and ctx require it.")


def run_training(cfg: ConfigContainer) -> dict[str, Any]:
    """Run the mini causal-LM training loop.

    Tutorial chapter: 7. Trainer wiring.
    Reading route:
    - `src/megatron/bridge/training/setup.py`
    - `src/megatron/bridge/training/train.py`

    Args:
        cfg: Validated mini config.

    Returns:
        Dictionary with final iteration and loss for smoke tests or notebooks.
    """
    raise NotImplementedError(
        "Chapter 7 TODO: initialize distributed, build providers, call setup_model_and_optimizer, "
        "loop train_step, log, checkpoint, and clean up."
    )
