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

from collections.abc import Callable

from mini_megatron.config import ConfigContainer


def qwen36_35b_a3b_tiny_config() -> ConfigContainer:
    """Return a tiny Qwen3.6-35B-A3B-inspired pretraining config.

    Tutorial chapter: 1. Config and recipe.
    Reading route: `src/megatron/bridge/recipes/qwen_vl/qwen35_vl.py`.
    """
    raise NotImplementedError("Chapter 1 TODO: build a tiny Qwen3.6-style ConfigContainer.")


def qwen36_35b_a3b_debug_config() -> ConfigContainer:
    """Return an even smaller config for CPU smoke tests and notebooks."""
    raise NotImplementedError("Chapter 1 TODO: build a debug ConfigContainer.")


RECIPE_REGISTRY: dict[str, Callable[[], ConfigContainer]] = {
    "qwen36_35b_a3b_tiny_config": qwen36_35b_a3b_tiny_config,
    "qwen36_35b_a3b_debug_config": qwen36_35b_a3b_debug_config,
}


def load_recipe(name: str) -> ConfigContainer:
    """Load a mini recipe by name.

    Args:
        name: Recipe function name.

    Returns:
        A config container.
    """
    raise NotImplementedError("Chapter 1 TODO: look up the recipe in RECIPE_REGISTRY and return it.")
