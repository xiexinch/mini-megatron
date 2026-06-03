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
from dataclasses import dataclass

from mini_megatron.config import DistributedConfig


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DistributedContext:
    """Resolved process identity for torchrun or Slurm launches."""

    rank: int
    local_rank: int
    world_size: int
    device: str

    @property
    def is_distributed(self) -> bool:
        """Return whether this process participates in a distributed job."""
        raise NotImplementedError("Chapter 2 TODO: return world_size > 1.")

    @property
    def is_rank0(self) -> bool:
        """Return whether this process is global rank 0."""
        raise NotImplementedError("Chapter 2 TODO: return rank == 0.")


def _get_int_env(primary: str, fallback: str | None, default: int) -> int:
    """Resolve an integer environment variable with an optional fallback."""
    raise NotImplementedError("Chapter 2 TODO: read torchrun env vars before Slurm fallback vars.")


def _torch_cuda_device(local_rank: int) -> str:
    """Return `cuda:{local_rank}` when CUDA is available, otherwise `cpu`."""
    raise NotImplementedError("Chapter 2 TODO: choose a device string for this local rank.")


def resolve_distributed_context() -> DistributedContext:
    """Resolve rank information from torchrun or Slurm environment variables."""
    raise NotImplementedError("Chapter 2 TODO: map RANK/LOCAL_RANK/WORLD_SIZE and Slurm equivalents.")


def init_distributed(config: DistributedConfig) -> DistributedContext:
    """Initialize torch.distributed when launched with more than one process."""
    raise NotImplementedError("Chapter 2 TODO: initialize torch.distributed only when needed.")


def barrier() -> None:
    """Synchronize all distributed ranks if the process group is initialized."""
    raise NotImplementedError("Chapter 2 TODO: call dist.barrier() only when distributed is initialized.")


def cleanup_distributed(config: DistributedConfig) -> None:
    """Destroy the process group if this trainer owns it."""
    raise NotImplementedError("Chapter 2 TODO: barrier then destroy the process group when configured.")


def rank0_log(ctx: DistributedContext, message: str, *args: object) -> None:
    """Log a message only on global rank 0."""
    raise NotImplementedError("Chapter 2 TODO: use logger.info only when ctx.is_rank0.")
