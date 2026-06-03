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

from collections.abc import Mapping


def causal_lm_forward_step(batch: Mapping[str, object], model: object) -> tuple[object, dict[str, float]]:
    """Run one causal language-model forward step.

    Tutorial chapter: 5. Forward step and loss.
    Reading route:
    - `3rdparty/Megatron-LM/pretrain_gpt.py`
    - `src/megatron/bridge/training/gpt_step.py`
    """
    raise NotImplementedError("Chapter 5 TODO: call the model with input_ids/labels and return loss metrics.")
