"""The Washizu table (鷲巣麻雀): the 4-player table of Tenhou, with glass tiles and no dead wall.

Everything but the flags and the action size is the 4-player table's. The wall is ``deck`` as
there: the hands are dealt from its end, the draws go down from ``FIRST_DRAW_IDX``, the n-th
replacement tile after a kan is ``deck[RINSHAN_IX + n]``, the k-th dora indicator is
``deck[FIRST_DORA_INDICATOR_IX - 2 * k]`` and its ura the tile below it. The wall is a uniform
shuffle, so these fixed places draw the tiles of Washizu's hole at random as well: the indicators
and the replacement tiles that the players take from the hole when they need them.

What is not the 4-player table's:

    GLASS_TILES       True: glass tiles (``mahjax.common.glass``); copy ``OPAQUE_COPY`` of each type
                      (``tile_id % 4``, ids 0-135) is the opaque one
    KAN_MOVES_HAITEI  False: a kan does not move the haitei line (no dead wall), so the round has 70
                      draws from the live wall, and the rivers hold 70 tiles at the exhaustive draw.
                      52 dealt + 70 draws + 4 replacements + 10 indicators = the 136 tiles.
    the actions       125: the 4-player ids and the opaque kinds (``action.Action``)
"""

from __future__ import annotations

from typing import Final

import jax.numpy as jnp

from mahjax.mahjong_4p.constants import (  # noqa: F401  (re-exported: the 4-player table)
    DEAD_WALL_TILES,
    DORA_ARRAY,
    FALSE,
    FIRST_DORA_INDICATOR_IX,
    FIRST_DRAW_IDX,
    HAS_CHI,
    HAS_FOUR_RIICHI_DRAW,
    HAS_FOUR_WIND_DRAW,
    HAS_KITA,
    HONBA_BONUS,
    HONBA_PER_PAYER,
    HONBA_SCORE,
    INITIAL_HAND_TILES,
    MAX_DISCARDS_PER_PLAYER,
    MAX_DORA_INDICATORS,
    MIN_LIVE_DRAWS_FOR_RIICHI,
    NO_WINNER_NONE,
    NO_WINNER_NORMAL,
    NOTEN_PENALTY_SCORE,
    NUM_PHYSICAL_TILES,
    NUM_PLAYERS,
    RIICHI_BET,
    RIICHI_BET_SCORE,
    RINSHAN_IX,
    STARTING_POINTS,
    SUDDEN_DEATH_ROUNDS,
    TARGET_POINTS,
    TARGET_SCORE,
    TILE_IDS,
    TRUE,
)

from .action import Action

GLASS_TILES: Final[bool] = True
KAN_MOVES_HAITEI: Final[bool] = False
OPAQUE_COPY: Final[int] = 3

DISCARD_OPAQUE: Final[int] = Action.DISCARD_OPAQUE
PON_OPAQUE: Final[int] = Action.PON_OPAQUE
CHI_OPAQUE: Final[tuple[int, int, int]] = (Action.CHI_L_OPAQUE, Action.CHI_M_OPAQUE, Action.CHI_R_OPAQUE)

LEGAL_ACTION_SIZE: Final[int] = Action.NUM_ACTION

ZERO_MASK_1D = jnp.zeros(Action.NUM_ACTION, dtype=jnp.bool_)
ZERO_MASK_2D = jnp.zeros((NUM_PLAYERS, Action.NUM_ACTION), dtype=jnp.bool_)
