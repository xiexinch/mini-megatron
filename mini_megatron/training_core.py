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

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from mini_megatron.config import ConfigContainer, TrainConfig
from mini_megatron.distributed import DistributedContext


class OptimizerLike(Protocol):
    """Minimal optimizer surface used by the training core."""

    param_groups: list[dict[str, Any]]

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        """Clear gradients before the forward-backward pass."""
        ...

    def step(self) -> object:
        """Apply one optimizer update."""
        ...


class SchedulerLike(Protocol):
    """Minimal sample-count scheduler surface."""

    def step(self, *, increment: int) -> None:
        """Advance the schedule by consumed global samples."""
        ...


ForwardStepFunc = Callable[[object, object], tuple[object, Mapping[str, float]]]
ForwardBackwardFunc = Callable[..., list[Mapping[str, float]]]


@dataclass(kw_only=True)
class TrainingSetup:
    """Objects materialized before entering the training loop."""

    model: object
    optimizer: OptimizerLike
    scheduler: SchedulerLike
    data_iterator: Iterator[object]
    num_microbatches: int
    world_size: int


@dataclass(frozen=True, kw_only=True)
class TrainStepResult:
    """Small return object for logging and tests."""

    loss_dict: dict[str, float]
    consumed_samples: int
    grad_norm: float | None = None


class MiniOptimizerParamScheduler:
    """Iteration LR scheduler skeleton that advances by Megatron-style sample counts."""

    def __init__(self, optimizer: OptimizerLike, train_config: TrainConfig) -> None:
        """Store optimizer and train config, then initialize LR state."""
        raise NotImplementedError("Chapter 6 TODO: store state and set iteration-0 learning rate.")

    def step(self, *, increment: int) -> None:
        """Update the learning rate and sample counter after an optimizer step."""
        raise NotImplementedError("Chapter 6 TODO: increment iteration/samples_seen and update optimizer lr.")


def cosine_lr(iteration: int, train_config: TrainConfig) -> float:
    """Return warmup plus cosine-decay learning rate."""
    raise NotImplementedError("Chapter 6 TODO: implement warmup plus cosine decay.")


def setup_model_and_optimizer(
    cfg: ConfigContainer,
    ctx: DistributedContext,
    *,
    model_provider: Callable[[ConfigContainer, DistributedContext], object],
    optimizer_provider: Callable[[ConfigContainer, object], OptimizerLike],
    scheduler_provider: Callable[[ConfigContainer, OptimizerLike], SchedulerLike],
    data_iterator_provider: Callable[[ConfigContainer, DistributedContext], Iterator[object]],
) -> TrainingSetup:
    """Materialize model, optimizer, scheduler, and data iterator.

    Tutorial chapter: 6. Megatron-LM training core.
    Reading route: `3rdparty/Megatron-LM/megatron/training/training.py`.
    """
    raise NotImplementedError("Chapter 6 TODO: call providers and return TrainingSetup.")


def forward_backward_no_pipeline(
    *,
    forward_step_func: ForwardStepFunc,
    data_iterator: Iterator[object],
    model: object,
    num_microbatches: int,
    forward_only: bool = False,
) -> list[Mapping[str, float]]:
    """Run a no-pipeline forward-backward schedule over microbatches.

    Reading route:
    `3rdparty/Megatron-LM/megatron/core/pipeline_parallel/schedules.py`.
    """
    raise NotImplementedError("Chapter 6 TODO: loop over microbatches, run forward_step, scale loss, backward.")


def train_step(
    forward_step_func: ForwardStepFunc,
    setup: TrainingSetup,
    cfg: ConfigContainer,
    *,
    forward_backward_func: ForwardBackwardFunc = forward_backward_no_pipeline,
    grad_clip_func: Callable[[object, float], float | None] | None = None,
) -> TrainStepResult:
    """Run one Megatron-style optimizer step."""
    raise NotImplementedError("Chapter 6 TODO: zero grad, forward-backward, clip, optimizer step, scheduler step.")


def average_metrics(metrics_by_microbatch: list[Mapping[str, float]]) -> dict[str, float]:
    """Average numeric metrics returned by each microbatch."""
    raise NotImplementedError("Chapter 6 TODO: average metric values across microbatches.")
