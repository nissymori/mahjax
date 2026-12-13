"""The rule-based player of the transparent table: the 4-player one (``mahjax.mahjong_4p.players``), which
does not see the glass, on the mask with the kinds folded together. A discard it picks is the glass
copy where that is legal and the opaque one otherwise; its calls take glass copies first."""

import jax.numpy as jnp

from mahjax._src.types import Array, PRNGKey
from mahjax.common import glass
from mahjax.common.action import Action as Action4
from mahjax.common.constants import NUM_TILE_TYPES
from mahjax.mahjong_4p.players import rule_based_player as _play_4p

from .action import Action


def rule_based_player(state, rng: PRNGKey) -> Array:
    folded = glass.merge_kinds(state.legal_action_mask, state.constants)[: Action4.NUM_ACTION]
    action = _play_4p(state.replace(legal_action_mask=folded), rng)
    t = jnp.clip(action, 0, NUM_TILE_TYPES - 1)
    to_opaque = (action < NUM_TILE_TYPES) & ~state.legal_action_mask[t]
    return jnp.where(to_opaque, Action.DISCARD_OPAQUE + action, action).astype(action.dtype)
