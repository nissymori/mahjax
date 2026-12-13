# Copyright 2025 The Mahjax Authors.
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

"""The step of the transparent table: the shared rules of ``mahjax.common.logic`` with the opaque kinds.

An opaque kind (``action.Action``: DISCARD_OPAQUE + t, PON_OPAQUE, CHI_*_OPAQUE) plays as its
4-player action with ``opaque_first``, which ``mahjax.common.glass`` reads when the copy leaves the
hand. The history records the 4-player action (a discard of type t, PON, CHI_*), as the other
tables do; which kind left a hand is in ``river_opaque`` and ``meld_opaque``. After the shared
step, the masks are split into the kinds (``glass.split_masks``).
"""

from typing import Literal, Optional, Tuple

import jax.numpy as jnp

from mahjax._src.types import Array, PRNGKey
from mahjax.common import glass
from mahjax.common.config import GameConfig
from mahjax.common.constants import NUM_TILE_TYPES
from mahjax.common.logic import (
    State,
    _advance_to_next_decision,
    _append_action_history,
    _apply_action,
)

from .action import Action


def to_shared_action(action: Array) -> Tuple[Array, Array]:
    """(the 4-player action, ``opaque_first``) of an action of the transparent table."""
    a = jnp.asarray(action, dtype=jnp.int32)
    is_discard = (Action.DISCARD_OPAQUE <= a) & (a < Action.DISCARD_OPAQUE + NUM_TILE_TYPES)
    is_pon = a == Action.PON_OPAQUE
    is_chi = (Action.CHI_L_OPAQUE <= a) & (a <= Action.CHI_R_OPAQUE)
    # CHI_L, CHI_M, CHI_R are 78, 80, 82.
    shared = jnp.where(
        is_discard,
        a - Action.DISCARD_OPAQUE,
        jnp.where(is_pon, Action.PON, jnp.where(is_chi, Action.CHI_L + 2 * (a - Action.CHI_L_OPAQUE), a)),
    )
    return shared, is_discard | is_pon | is_chi


def _step(
    state: State,
    action: Array,
    key: PRNGKey,
    game_config: Optional[GameConfig] = None,
    round_end: Literal["auto", "confirm"] = "auto",
) -> State:
    """``mahjax.common.logic._step`` with the opaque kinds, then the split masks."""
    shared, opaque_first = to_shared_action(action)
    state = _append_action_history(state, shared)
    state = _apply_action(state, shared, key, game_config, round_end, opaque_first=opaque_first)
    state = _advance_to_next_decision(state, game_config)
    return glass.split_masks(state)
