# Copyright 2026 The Mahjax Authors.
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

"""The network of ``red_4p_ppo_v0``: a copy of ``examples/ppo/network.py``, with the dtype of the activations as an
argument of ``ActorCritic`` (the training ran them in bfloat16; ``make_baseline_model`` runs them in float32), and
``DTypeLike`` as the type of the dtypes (for mypy)."""

from functools import partial

import flax.linen as nn
import jax.numpy as jnp
from jax.typing import DTypeLike

orthogonal = nn.initializers.orthogonal


class Conv(nn.Module):
    """A convolution of width 3 along the tile types, written as a matrix product (faster on a GPU)."""

    channels: int
    dtype: DTypeLike = jnp.float32

    @nn.compact
    def __call__(self, x):
        x = jnp.pad(x, ((0, 0), (1, 1), (0, 0)))
        x = jnp.concatenate([x[:, :-2], x[:, 1:-1], x[:, 2:]], axis=-1)
        return nn.Dense(self.channels, kernel_init=orthogonal(2**0.5), dtype=self.dtype)(x)


class ResBlock(nn.Module):
    channels: int
    dtype: DTypeLike

    @nn.compact
    def __call__(self, x):
        y = x
        for _ in range(2):
            y = nn.relu(nn.LayerNorm(dtype=self.dtype)(y))
            y = Conv(self.channels, self.dtype)(y)
        # Channel attention
        Dense = partial(nn.Dense, dtype=self.dtype)
        mlp = nn.Sequential([Dense(self.channels // 16), nn.relu, Dense(self.channels)])
        gate = nn.sigmoid(mlp(y.mean(axis=1)) + mlp(y.max(axis=1)))
        return x + y * gate[:, None]


class ResNet(nn.Module):
    channels: int = 256
    blocks: int = 9
    dtype: DTypeLike = jnp.bfloat16

    @nn.compact
    def __call__(self, x):
        x = Conv(self.channels)(x)
        x = x + self.param("tile_embedding", orthogonal(2**0.5), (34, self.channels))
        x = x.astype(self.dtype)
        for _ in range(self.blocks):
            x = ResBlock(self.channels, self.dtype)(x)
        x = nn.relu(nn.LayerNorm(dtype=self.dtype)(x))
        x = nn.relu(Conv(32, self.dtype)(x))
        return x.reshape(len(x), -1).astype(jnp.float32)


class ActorCritic(nn.Module):
    """Features (batch, 34, channels) -> policy logits (batch, num_actions) and value logits (batch, num_bins)."""

    num_actions: int
    num_bins: int = 193
    dtype: DTypeLike = jnp.bfloat16

    @nn.compact
    def __call__(self, x):
        x = ResNet(dtype=self.dtype)(x)

        def head(outputs):
            y = nn.relu(nn.Dense(512, kernel_init=orthogonal(2**0.5))(x))
            return nn.Dense(outputs, kernel_init=orthogonal(0.01))(y)

        return head(self.num_actions), head(self.num_bins)
