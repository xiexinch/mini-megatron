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

from dataclasses import dataclass

import torch
from torch import nn

from mini_megatron.config import Qwen36ModelConfig


@dataclass
class CausalLMOutput:
    """Output object for the mini causal language model."""

    logits: torch.Tensor
    loss: torch.Tensor | None


class RMSNorm(nn.Module):
    """Root mean square normalization skeleton used by Qwen-family models."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        raise NotImplementedError("Chapter 4 TODO: create the learnable RMSNorm weight and store eps.")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize hidden states by their root mean square."""
        raise NotImplementedError("Chapter 4 TODO: implement RMSNorm forward.")


class RotaryEmbedding(nn.Module):
    """RoPE frequency skeleton for Qwen-style attention."""

    def __init__(self, head_dim: int, rope_theta: float) -> None:
        super().__init__()
        raise NotImplementedError("Chapter 4 TODO: precompute inverse RoPE frequencies.")

    def forward(self, seq_length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cosine and sine RoPE tensors for a sequence length."""
        raise NotImplementedError("Chapter 4 TODO: build cos/sin tensors from positions and inverse frequencies.")


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to a `[batch, seq, heads, head_dim]` tensor."""
    raise NotImplementedError("Chapter 4 TODO: rotate even/odd head dimensions.")


class Qwen36Attention(nn.Module):
    """Grouped-query causal self-attention skeleton."""

    def __init__(self, config: Qwen36ModelConfig) -> None:
        super().__init__()
        raise NotImplementedError("Chapter 4 TODO: define q/k/v/o projections, RoPE, and dropout.")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run causal grouped-query attention."""
        raise NotImplementedError("Chapter 4 TODO: implement GQA with RoPE and a causal mask.")


class Qwen36MLP(nn.Module):
    """SwiGLU feed-forward block skeleton."""

    def __init__(self, config: Qwen36ModelConfig) -> None:
        super().__init__()
        raise NotImplementedError("Chapter 4 TODO: define gate/up/down projections.")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run SwiGLU feed-forward projection."""
        raise NotImplementedError("Chapter 4 TODO: implement silu(gate) * up, then down projection.")


class Qwen36SparseMoE(nn.Module):
    """Simple top-k sparse MoE block skeleton for learning the routing idea."""

    def __init__(self, config: Qwen36ModelConfig) -> None:
        super().__init__()
        raise NotImplementedError("Chapter 4 TODO: define router and expert MLP modules.")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Route tokens to top-k experts and combine expert outputs."""
        raise NotImplementedError("Chapter 4 TODO: implement top-k routing and weighted expert accumulation.")


class Qwen36DecoderLayer(nn.Module):
    """One pre-norm Qwen-style decoder layer skeleton."""

    def __init__(self, config: Qwen36ModelConfig, layer_idx: int) -> None:
        super().__init__()
        raise NotImplementedError("Chapter 4 TODO: wire attention, norms, MLP/MoE, and residual paths.")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run one decoder block."""
        raise NotImplementedError("Chapter 4 TODO: implement attention residual then feed-forward residual.")


class Qwen36ForCausalLM(nn.Module):
    """Compact Qwen3.6-style causal LM skeleton."""

    def __init__(self, config: Qwen36ModelConfig) -> None:
        super().__init__()
        raise NotImplementedError("Chapter 4 TODO: define embeddings, decoder layers, final norm, and LM head.")

    def _init_weights(self, module: nn.Module) -> None:
        """Initialize linear and embedding weights."""
        raise NotImplementedError("Chapter 4 TODO: initialize Linear and Embedding modules.")

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None) -> CausalLMOutput:
        """Run causal LM forward and optional cross-entropy loss."""
        raise NotImplementedError("Chapter 4 TODO: embed tokens, run layers, project logits, and compute loss.")
