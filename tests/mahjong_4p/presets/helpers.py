"""State builders shared by the tests of the rule presets (``mahjax.mahjong_4p.config``)."""

import functools
from typing import Dict, List

import jax
import jax.numpy as jnp

from mahjax.common.action import Action
from mahjax.common.config import GameConfig
from mahjax.common.hand import Hand
from mahjax.common.logic import TILE_RANGE, _replace_state, v_can_win
from mahjax.common.tile import Tile
from mahjax.mahjong_4p.env import Mahjong4p

STEP_KEY = jax.random.PRNGKey(0)  # wall key for round transitions

_SUIT_BASE = {"m": 0, "p": 9, "s": 18, "z": 27}


def tiles(text: str) -> List[int]:
    """The tile types of ``"123m 456p 77s 11z"``: m, p and s are the suits, z the honors
    (1z-7z: East, South, West, North, White, Green, Red)."""
    out: List[int] = []
    for group in text.split():
        base = _SUIT_BASE[group[-1]]
        out.extend(base + int(digit) - 1 for digit in group[:-1])
    return out


def tile(text: str) -> int:
    """The tile type of one tile, e.g. ``tile("5p")``."""
    (only,) = tiles(text)
    return only


def counts(text: str) -> jnp.ndarray:
    """A concealed hand (37 counts, no red fives) from ``tiles`` notation."""
    hand = jnp.zeros(Tile.NUM_TILE_TYPE_WITH_RED, dtype=jnp.int8)
    for t in tiles(text):
        hand = hand.at[t].add(1)
    return hand


def with_hands(state, hands: Dict[int, str]):
    """``state`` with the concealed hands of the given seats replaced, and every seat's
    waits (``can_win``) recomputed from its hand, as for a 13-tile hand between turns."""
    hand_with_red = state.players.hand_with_red
    for seat, text in hands.items():
        hand_with_red = hand_with_red.at[seat].set(counts(text))
    hand = jax.vmap(Hand.to_34)(hand_with_red)
    return _replace_state(state, hand_with_red=hand_with_red, hand=hand, can_win=v_can_win(hand, TILE_RANGE))


class _CompiledEnv:
    """An env whose ``init`` and ``step`` are jitted; every other attribute is the env's."""

    def __init__(self, env):
        self._env = env
        self.init = jax.jit(env.init)
        self.step = jax.jit(env.step)

    def __getattr__(self, name):
        return getattr(self._env, name)


@functools.lru_cache(maxsize=None)
def compiled_env(game_config: GameConfig, round_mode: str = "half", round_end: str = "auto") -> _CompiledEnv:
    """``Mahjong4p(...)`` with ``init`` and ``step`` jitted, one per configuration and process."""
    return _CompiledEnv(Mahjong4p(game_config=game_config, round_mode=round_mode, round_end=round_end))


def end_of_round_state(env, **overrides):
    """South 4 has just ended in an exhaustive draw with every player noten (the deal
    passes); ``overrides`` set any field, e.g. ``score``, ``round``, ``has_won``."""
    state = env.init(jax.random.PRNGKey(7))
    mask = jnp.zeros_like(state.players.legal_action_mask).at[:, Action.DUMMY].set(True)
    fields = dict(
        dealer=jnp.int8(0),
        current_player=jnp.int8(0),
        round=jnp.int8(7),
        round_limit=jnp.int8(env.round_limit),
        honba=jnp.int32(0),
        kyotaku=jnp.int8(0),
        dummy_count=jnp.int8(0),
        has_won=jnp.zeros(4, dtype=jnp.bool_),
        can_win=jnp.zeros_like(state.players.can_win),
        terminated_round=True,
        draw_next=False,
        legal_action_mask=mask,
    )
    fields.update(overrides)
    return _replace_state(state, **fields)
