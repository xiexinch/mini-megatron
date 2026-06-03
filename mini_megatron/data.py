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

from pathlib import Path
from typing import Any

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ModuleNotFoundError:
    torch = None
    DataLoader = object
    Dataset = object

from mini_megatron.config import DataConfig
from mini_megatron.distributed import DistributedContext


class ByteTokenizer:
    """Tiny byte-level tokenizer skeleton for local tutorials without HF dependencies."""

    pad_id: int = 0
    offset: int = 1

    def encode(self, text: str) -> list[int]:
        """Encode UTF-8 bytes into positive token IDs."""
        raise NotImplementedError("Chapter 3 TODO: convert UTF-8 bytes to token IDs with an offset.")


class MockTokenDataset(Dataset):
    """Deterministic random token dataset skeleton for language-model smoke tests."""

    def __init__(self, *, vocab_size: int, seq_length: int, num_samples: int, seed: int) -> None:
        """Store mock dataset settings."""
        raise NotImplementedError("Chapter 3 TODO: store vocab_size, seq_length, num_samples, and seed.")

    def __len__(self) -> int:
        """Return the number of mock samples."""
        raise NotImplementedError("Chapter 3 TODO: return num_samples.")

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return shifted next-token prediction tensors for one sample."""
        raise NotImplementedError("Chapter 3 TODO: create seq_length + 1 tokens, then split input_ids/labels.")


class JsonlTokenDataset(Dataset):
    """JSONL dataset skeleton accepting either `tokens` arrays or `text` strings."""

    def __init__(self, path: str | Path, *, seq_length: int, vocab_size: int) -> None:
        """Load JSONL records and store tokenization settings."""
        raise NotImplementedError("Chapter 3 TODO: read JSONL records and initialize ByteTokenizer.")

    def __len__(self) -> int:
        """Return the number of JSONL records."""
        raise NotImplementedError("Chapter 3 TODO: return the record count.")

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return shifted next-token prediction tensors for one JSONL record."""
        raise NotImplementedError("Chapter 3 TODO: tokenize, pad/trim, tensorize, and shift.")

    def _tokens_from_record(self, record: dict[str, Any]) -> list[int]:
        """Extract integer token IDs from a JSONL record."""
        raise NotImplementedError("Chapter 3 TODO: handle `tokens` and `text` records.")

    def _pad_or_trim(self, tokens: list[int]) -> list[int]:
        """Pad or trim tokens to `seq_length + 1`."""
        raise NotImplementedError("Chapter 3 TODO: make every record exactly seq_length + 1 tokens.")


def collate_lm_batch(samples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack language-model samples into a microbatch."""
    raise NotImplementedError("Chapter 3 TODO: stack input_ids and labels along the batch dimension.")


def build_dataloader(data_config: DataConfig, ctx: DistributedContext, *, seed: int, micro_batch_size: int) -> DataLoader:
    """Build the training dataloader for mock or JSONL token data."""
    raise NotImplementedError("Chapter 3 TODO: choose dataset, sampler, shuffle, and DataLoader options.")
