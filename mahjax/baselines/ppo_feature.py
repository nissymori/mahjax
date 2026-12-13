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

"""The input of the network of ``red_4p_ppo_v0``: a copy of ``examples/ppo/feature.py``.

The trained weights fit only this input. ``tests/test_baselines.py`` checks that the two files give the same arrays.
"""

import jax
import jax.numpy as jnp

from mahjax.common.action import Action
from mahjax.mahjong_4p.constants import DORA_ARRAY


def tile_type(tile):  # 34, 35, 36 are the red fives; -1 is no tile
    return jnp.where(tile >= 34, 9 * (tile - 34) + 4, tile)


def one_hot(x, n):  # all 0 if x is not in [0, n)
    return jax.nn.one_hot(x, n, dtype=jnp.float32)


def at_least(count, n):  # [count >= 1, ..., count >= n]
    return (count[..., None] > jnp.arange(n)).astype(jnp.float32)


def everywhere(*values):  # the same values for all tile types
    return jnp.tile(jnp.hstack(values), (34, 1))


def index_per_player(mask, player):
    """Numbers the events in `mask` of each player 0, 1, 2, ... The other events get 999."""
    count = jnp.cumsum(mask[:, None] & (player[:, None] == jnp.arange(4)), axis=0)
    return jnp.where(mask, count[jnp.arange(len(mask)), player] - 1, 999)


def features(obs):
    """Shape (34, 889)."""
    obs = jax.tree.map(lambda x: x.astype(jnp.int32), obs)

    # The events of this round, oldest first
    player, action, tsumogiri = obs["action_history"]
    num_events = (action >= 0).sum()
    age = (num_events - jnp.arange(len(action))) / 128
    tile = tile_type(action)
    discard = tsumogiri >= 0
    riichi = action == Action.RIICHI
    call = (action >= Action.PON) & (action <= Action.CHI_R_RED)
    self_kan = (action >= 37) & (action <= 70)  # closed or added: 37 + tile type

    # My hand, and what I know about each tile type
    draw = one_hot(tile_type(obs["last_draw"]), 34)
    after_call = obs["is_discard_node"] * (obs["last_draw"] < 0)
    wait = obs["discard_can_win"] > 0  # [discard, winning tile]
    unseen = 4 - obs["tiles_seen"]
    yakuhai = one_hot(27 + obs["seat_wind"], 34) + one_hot(27 + obs["prevalent_wind"], 34) + (jnp.arange(34) >= 31)
    dora = jnp.zeros(34).at[DORA_ARRAY[tile_type(obs["dora_indicators"])]].add(obs["dora_indicators"] >= 0)
    in_river = jnp.zeros((34, 4)).at[tile, player].max(discard)
    riichi_before = jnp.cumsum(riichi[:, None] & (player[:, None] == jnp.arange(4)), axis=0) > 0
    after_riichi = jnp.zeros((34, 4)).at[tile].max(discard[:, None] & riichi_before)
    hand = [
        at_least(obs["hand"], 4),
        obs["is_red"],
        one_hot(obs["discard_shanten"][:, 0], 9),  # shanten after each discard: standard hand,
        one_hot(obs["discard_shanten"][:, 1], 14),  # seven pairs,
        one_hot(obs["discard_shanten"][:, 2], 14),  # thirteen orphans
        obs["can_win"] * (1 - after_call),  # MahJax does not update can_win after a call
        wait,
        wait.sum(1) / 13,
        jnp.minimum((wait * unseen).sum(1), 31) / 31,
        draw,
        draw * (obs["last_draw"] >= 34),
        at_least(yakuhai, 2),
        at_least(obs["tiles_seen"], 4),
        at_least(dora, 4),
        in_river,
        after_riichi[:, 1:],  # discarded by anyone after the riichi of each opponent
        everywhere(one_hot(obs["shanten_count"] + 1, 10), obs["furiten"], obs["is_discard_node"]),
    ]

    # Melds: 10 channels for each of 4 players x 4 melds
    kind, called, source = obs["melds"]  # kind: the action that made the meld, -1 for no meld
    called_type = jnp.where(kind >= 0, tile_type(called), -1)
    chi = (kind >= Action.CHI_L) & (kind <= Action.CHI_R_RED)
    pon = (kind == Action.PON) | (kind == Action.PON_RED)
    lowest = called_type - chi * (kind - Action.CHI_L) // 2
    at_called = one_hot(called_type, 34)
    run = sum(one_hot(lowest + i, 34) for i in range(3))
    copies = jnp.where(chi[..., None], run, jnp.where(pon, 3, 4)[..., None] * at_called)
    red_from_hand = jnp.isin(kind, jnp.array([Action.PON_RED, Action.CHI_L_RED, Action.CHI_M_RED, Action.CHI_R_RED]))
    red_five = jnp.where(red_from_hand, called_type // 9 * 9 + 4, -1)
    closed_kan = self_kan & ((kind[player] == action[:, None]) & (source[player] == 0)).any(1)
    made = index_per_player(call | closed_kan, player)
    meld_age = jnp.zeros((4, 4)).at[player, made].set(age, mode="drop")
    melds = jnp.concatenate(
        [
            at_least(copies, 4),
            at_called[..., None] * one_hot(source - 1, 3)[:, :, None],  # called from right, across, left
            at_called[..., None] * (called >= 34)[:, :, None, None],  # the called tile is a red five
            one_hot(red_five, 34)[..., None],  # a red five came from the hand
            at_called[..., None] * meld_age[:, :, None, None],
        ],
        axis=-1,
    ).transpose(2, 0, 1, 3)

    # Rivers: 6 channels for each of 4 players x 24 discards, in order
    event = [discard, action >= 34, tsumogiri == 1, jnp.roll(call, -1), jnp.roll(riichi, 1), age]
    rivers = jnp.zeros((34, 4, 24, 6))
    rivers = rivers.at[tile, player, index_per_player(discard, player)].set(jnp.stack(event, axis=1), mode="drop")

    table = [
        everywhere(jnp.zeros(4).at[player].add(riichi * age)),
        jnp.zeros((34, 4)).at[action - 37, player].add(self_kan * age, mode="drop"),
        everywhere(
            obs["riichi"],
            obs["ippatsu"],
            obs["is_hand_concealed"],
            (obs["scores"] + 250) / 1250,
            obs["round"] / 11,
            obs["round_limit"] / 11,
            obs["honba"] / 10,
            obs["kyotaku"] / 10,
            obs["wall_remaining"] / 70,
            one_hot(obs["prevalent_wind"], 3),
            one_hot(obs["seat_wind"], 4),
            one_hot(obs["last_player"] + 1, 5),
        ),
        one_hot(tile_type(obs["target"]), 34),  # the tile that I can call or win on
        everywhere(num_events / 128),
    ]

    return jnp.column_stack(hand + [melds.reshape(34, -1), rivers.reshape(34, -1)] + table)
