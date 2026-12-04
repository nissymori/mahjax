"""The observation of the Washizu game: the 4-player observation and what the glass shows.

Every key of ``mahjax.mahjong_4p.observation._observe_dict`` is here with its meaning, computed
with the opaque discards folded into the discards of their types (``glass.merge_kinds``), so that
``is_discard_node``, ``last_draw`` and ``discard_can_win`` see every legal discard. Two keys count
more than on the 4-player table:

- tiles_seen: (34,) int8, also the glass tiles in the other players' concealed hands: every copy
  that this seat sees, [0, 4].
- wall_remaining: () int32, the draws left from the wall, as on the 4-player table. A kan does not
  move the haitei line here, so it is 70 minus the tiles in the rivers between turns.

The keys of the glass, in seat order me, right, across, left (as ``scores``):

- glass_hand: (4, 34) int8, the glass copies of each type in each concealed hand, [0, 3]. Row 0 is
  what the others see of my hand.
- opaque_hand: (34,) bool, my concealed hand holds the opaque copy of the type.
- opaque_count: (4,) int8, the opaque tiles in each concealed hand, [0, 14]: what the others do
  not see. Row 0 is mine.
- opaque_seen: (34,) bool, the opaque copy of the type is visible to me: in my hand, in a river,
  in a meld, or a revealed dora indicator. A hidden tile of another player is never of such a type.
- river_opaque: (4, 24) bool, the discard in the river slot is the opaque copy (the slots of
  ``action_history``'s discards of each seat, in order; called ones too).
- meld_opaque: (4, 4) int8, bit j: the meld holds the opaque copy of its type j (a chi: its lowest
  type + j; a pon or a kan: j = 0). The slots of ``melds``.
- last_draw_opaque: () bool, ``last_draw`` is the opaque copy (False when ``last_draw`` is -1).
"""

from typing import Dict

import jax.numpy as jnp

from mahjax._src.types import Array
from mahjax.common import glass
from mahjax.mahjong_4p import observation as _obs4

from .constants import NUM_PLAYERS


def _folded(state):
    """The state with the opaque discards folded into the discards of their types, for the 4-player
    observation (it reads the discard ids 0-36 only)."""
    return state.replace(legal_action_mask=glass.merge_kinds(state.legal_action_mask, state.constants))


def _glass_keys(state, obs: Dict[str, Array]) -> Dict[str, Array]:
    c_p = state.current_player
    order = (jnp.arange(NUM_PLAYERS) + c_p) % NUM_PLAYERS
    p = state.players
    held = p.opaque
    glass_hand = (p.hand.astype(jnp.int32) - held.astype(jnp.int32)).astype(jnp.int8)
    others = jnp.arange(NUM_PLAYERS) != c_p
    others_glass = jnp.where(others[:, None], glass_hand, 0).astype(jnp.int32).sum(axis=0)
    obs = dict(obs)
    obs["tiles_seen"] = (obs["tiles_seen"].astype(jnp.int32) + others_glass).astype(jnp.int8)
    obs["glass_hand"] = glass_hand[order]
    obs["opaque_hand"] = held[c_p]
    obs["opaque_count"] = held.sum(axis=-1).astype(jnp.int8)[order]
    obs["opaque_seen"] = glass.opaque_public(state) | held[c_p]
    obs["river_opaque"] = p.river_opaque[order]
    obs["meld_opaque"] = p.meld_opaque[order]
    obs["last_draw_opaque"] = (obs["last_draw"] >= 0) & state.round_state.last_draw_opaque
    return obs


def _observe_dict(state) -> Dict[str, Array]:
    """The observation of the current player; see the module."""
    return _glass_keys(state, _obs4._observe_dict(_folded(state)))


def _observe_2D(state) -> None:
    """TBD"""
    pass


def _observe_privileged_dict(state) -> Dict[str, Array]:
    """``_observe_dict`` plus the other players' concealed hands (HIDDEN INFORMATION; see
    ``mahjax.mahjong_4p.observation._observe_privileged_dict``), and their opaque copies:

    - others_opaque: (3, 34) bool, rows right, across, left: the hand holds the opaque copy."""
    obs = _glass_keys(state, _obs4._observe_privileged_dict(_folded(state)))
    others = (jnp.arange(1, NUM_PLAYERS) + state.current_player) % NUM_PLAYERS
    obs["others_opaque"] = state.players.opaque[others]
    return obs


def _observe_privileged_2D(state) -> None:
    """TBD"""
    pass


__all__ = ["_observe_dict", "_observe_privileged_dict"]
