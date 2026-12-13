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

"""Glass tiles (the transparent table, ``mahjax.transparent_4p``).

Of the four copies of each tile type, three are glass and one is opaque. Every player sees a
glass tile wherever it is, in a hand too; an opaque tile in a hand only its holder sees. The
table has no red fives, so a hand is a count per tile type, and of those copies at most one is
the opaque one.

``mahjax.common.logic`` calls these functions behind the static flag ``GLASS_TILES`` of the
table's constants, so the other tables trace none of this. The state of a glass table has
five more fields:

    round_state.deck_opaque       (NUM_PHYSICAL_TILES,) bool  the wall position holds the opaque copy of its type
    round_state.last_draw_opaque  () bool                     ``last_draw`` is the opaque copy
    players.opaque                (NUM_PLAYERS, 34) bool      the concealed hand holds the opaque copy of the type
    players.river_opaque          (NUM_PLAYERS, MAX_DISCARDS_PER_PLAYER) bool  the discard is the opaque copy
    players.meld_opaque           (NUM_PLAYERS, MAX_MELDS_PER_PLAYER) int8     bit j: the meld holds the opaque
                                  copy of its type j (a chi: its lowest type + j; a pon or a kan: j = 0)

THE KIND THAT LEAVES A HAND. When a hand holds both kinds of a type, the action says which kind
leaves it (``opaque_first``, from ``mahjax.transparent_4p.logic``): a discard from the hand (a
discard of type t, or DISCARD_OPAQUE + t), a pon (PON, or PON_OPAQUE), a chi (CHI_*, or
CHI_*_OPAQUE: the opaque copy of each of its two hand types that the hand holds). TSUMOGIRI
discards the drawn tile, of whichever kind. A kan takes every copy of the type in the hand.
``split_masks`` offers a kind only where the hand holds it, so a legal action never asks for a
copy that is not there.
"""

import jax.numpy as jnp

from mahjax._src.types import Array
from mahjax.common.action import Action
from mahjax.common.constants import COPIES_PER_TILE, FALSE, INITIAL_HAND_TILES
from mahjax.common.meld import Meld
from mahjax.common.tile import River, Tile

NUM_TILE_TYPE = Tile.NUM_TILE_TYPE
_CHI_PLAIN = (Action.CHI_L, Action.CHI_M, Action.CHI_R)


def has_glass(constants) -> bool:
    """Whether the table has glass tiles (a static Python bool)."""
    return bool(getattr(constants, "GLASS_TILES", False))


def _with(state, players=None, round_state=None):
    """``state`` with some fields of ``players`` and of ``round_state`` replaced."""
    updates = {}
    if players:
        updates["players"] = state.players.replace(**players)
    if round_state:
        updates["round_state"] = state.round_state.replace(**round_state)
    return state.replace(**updates)


# ------------------------------------------------------------------------- the wall


def deck_opaque(tile_ids: Array, constants) -> Array:
    """The opaque flag of each wall position, from the tile ids (0-135) the wall was shuffled into:
    copy ``OPAQUE_COPY`` (``tile_id % 4``) of each type is the opaque one."""
    return (tile_ids % COPIES_PER_TILE) == constants.OPAQUE_COPY


def on_deal(state, opaque_flags: Array, first_draw_ix: Array):
    """A new round: the wall's flags, the opaque copies in the dealt hands (``_deal_hands``: the
    end of the wall, ``INITIAL_HAND_TILES`` per player in seat order), and in the dealer's first
    draw, ``deck[first_draw_ix]``."""
    c = state.constants
    n = c.NUM_PLAYERS
    deck = state.round_state.deck
    start = c.NUM_PHYSICAL_TILES - INITIAL_HAND_TILES * n
    ix = start + jnp.arange(INITIAL_HAND_TILES * n, dtype=jnp.int32).reshape(n, INITIAL_HAND_TILES)
    types = Tile.to_tile_type(deck[ix])
    rows = jnp.broadcast_to(jnp.arange(n)[:, None], types.shape)
    counts = jnp.zeros((n, NUM_TILE_TYPE), dtype=jnp.int32).at[rows, types].add(opaque_flags[ix].astype(jnp.int32))
    state = _with(
        state,
        players={
            "opaque": counts > 0,
            "river_opaque": jnp.zeros_like(state.players.river_opaque),
            "meld_opaque": jnp.zeros_like(state.players.meld_opaque),
        },
        round_state={"deck_opaque": opaque_flags, "last_draw_opaque": FALSE},
    )
    return on_draw(state, state.current_player, first_draw_ix)


def on_draw(state, player: Array, ix: Array):
    """``player`` draws ``deck[ix]``, from the live wall or as a replacement after a kan."""
    t = Tile.to_tile_type(state.round_state.deck[ix])
    o = state.round_state.deck_opaque[ix]
    opaque = state.players.opaque
    return _with(
        state,
        players={"opaque": opaque.at[player, t].set(opaque[player, t] | o)},
        round_state={"last_draw_opaque": o},
    )


# --------------------------------------------------------------- a tile leaves a hand


def _hand_kinds(state, player: Array, tile_type: Array):
    """(glass copies, the opaque copy held) of ``tile_type`` in ``player``'s concealed hand."""
    held = state.players.opaque[player, tile_type]
    glass = state.players.hand[player, tile_type].astype(jnp.int32) - held.astype(jnp.int32)
    return glass, held


def discard_kind(state, player: Array, tile: Array, is_tsumogiri: Array, opaque_first: Array) -> Array:
    """Whether a discard of ``tile`` takes the opaque copy. Read from the state before the discard.

    TSUMOGIRI takes the drawn tile. A discard from the hand takes the kind that the action names
    (``opaque_first``), from the copies besides the drawn tile; if the hand holds only the other
    kind there, it takes that one (an illegal action under ``split_masks``, so only the state of a
    step that the env then rejects)."""
    t = Tile.to_tile_type(tile)
    rs = state.round_state
    glass, held = _hand_kinds(state, player, t)
    drawn_here = (rs.last_draw >= 0) & (Tile.to_tile_type(rs.last_draw) == t)
    opaque_besides = held & ~(drawn_here & rs.last_draw_opaque)
    glass_besides = glass - (drawn_here & ~rs.last_draw_opaque).astype(jnp.int32)
    from_hand = opaque_besides & (opaque_first | (glass_besides <= 0))
    return jnp.where(is_tsumogiri, rs.last_draw_opaque, from_hand)


def apply_discard(state, player: Array, tile: Array, took_opaque: Array, river_ix: Array):
    """The discard of ``discard_kind`` leaves the hand for the river slot ``river_ix``."""
    t = Tile.to_tile_type(tile)
    p = state.players
    return _with(
        state,
        players={
            "opaque": p.opaque.at[player, t].set(p.opaque[player, t] & ~took_opaque),
            "river_opaque": p.river_opaque.at[player, river_ix].set(took_opaque),
        },
        round_state={"last_draw_opaque": FALSE},
    )


def _called_opaque(state, discarder: Array) -> Array:
    """Whether the discard that a call takes, the last one of ``discarder``, is the opaque copy."""
    p = state.players
    return p.river_opaque[discarder, p.discard_counts[discarder].astype(jnp.int32) - 1]


def meld_from_call(pre, player: Array, discarder: Array, target: Array, action: Array, opaque_first: Array):
    """The opaque copies that a PON, CHI_* or OPEN_KAN (``action``, a 4-player id) puts into the
    meld, read from the state ``pre`` before the call: (bits of ``meld_opaque``, the opaque
    copies that leave the hand, as a (34,) bool). The copies from the hand are of the kind that
    the action names first, and of the other kind when the first does not give enough of them."""
    t = Tile.to_tile_type(target)
    called = _called_opaque(pre, discarder)
    chi_index = Meld._chi_index(action)
    is_chi = chi_index >= 0
    low = jnp.where(is_chi, t - chi_index, t)
    n_from_hand = jnp.where(action == Action.OPEN_KAN, 3, 2)
    bits = jnp.int32(0)
    leaves = jnp.zeros(NUM_TILE_TYPE, dtype=jnp.bool_)
    for j in range(3):
        u = jnp.clip(low + j, 0, NUM_TILE_TYPE - 1)
        in_run = jnp.where(is_chi, True, j == 0)
        is_target = (low + j) == t
        from_hand = in_run & ~(is_chi & is_target)
        n = jnp.where(is_chi, 1, n_from_hand)
        glass, held = _hand_kinds(pre, player, u)
        takes = from_hand & held & (opaque_first | (glass < n))
        has = takes | (in_run & is_target & called)
        bits = bits | (has.astype(jnp.int32) << j)
        leaves = leaves.at[u].set(leaves[u] | takes)
    return bits, leaves


def apply_meld(state, player: Array, slot: Array, bits: Array, leaves: Array, add: bool = False):
    """Write a meld's opaque bits into ``slot`` (or add them to the bits there, for an added kan)
    and take the opaque copies that left the hand out of it."""
    p = state.players
    bits = bits.astype(p.meld_opaque.dtype)
    new_bits = (p.meld_opaque[player, slot] | bits) if add else bits
    return _with(
        state,
        players={
            "opaque": p.opaque.at[player].set(p.opaque[player] & ~leaves),
            "meld_opaque": p.meld_opaque.at[player, slot].set(new_bits),
        },
    )


def meld_from_self_kan(pre, player: Array, tile_type: Array):
    """A closed or added kan takes every copy of the type in the hand: (bits, leaves) as
    ``meld_from_call``."""
    held = pre.players.opaque[player, tile_type]
    leaves = jnp.zeros(NUM_TILE_TYPE, dtype=jnp.bool_).at[tile_type].set(held)
    return held.astype(jnp.int32), leaves


# ---------------------------------------------------------------------- the masks


def merge_kinds(mask: Array, constants) -> Array:
    """A mask (one row, or one row per player) with each opaque discard folded into the discard
    of its type: a discard of type t is legal if either kind is. The shared rules build the
    4-player bits only, so the merge of a split row gives the row that they built, and
    ``split_masks`` is idempotent."""
    opq = constants.DISCARD_OPAQUE
    discard = mask[..., :NUM_TILE_TYPE] | mask[..., opq : opq + NUM_TILE_TYPE]
    return mask.at[..., :NUM_TILE_TYPE].set(discard)


def split_masks(state):
    """Every player's mask with the kinds split: the 4-player bits that the shared rules set become
    the glass action and the opaque action, each where the hand holds that kind. Then the env's
    mask is the current player's row, as ``_claims_open_to``."""
    c = state.constants
    p = state.players
    rs = state.round_state
    n = c.NUM_PLAYERS
    rows = merge_kinds(p.legal_action_mask, c)
    hand = p.hand.astype(jnp.int32)
    held = p.opaque
    glass = hand - held.astype(jnp.int32)

    # Discards: the copies besides the drawn tile, which only the current player holds.
    is_drawer = (jnp.arange(n) == state.current_player)[:, None] & (rs.last_draw >= 0)
    drawn = is_drawer & (jnp.arange(NUM_TILE_TYPE)[None, :] == Tile.to_tile_type(rs.last_draw))
    glass_besides = glass - (drawn & ~rs.last_draw_opaque).astype(jnp.int32)
    opaque_besides = held & ~(drawn & rs.last_draw_opaque)
    discard = rows[:, :NUM_TILE_TYPE]
    opq = c.DISCARD_OPAQUE
    rows = rows.at[:, :NUM_TILE_TYPE].set(discard & (glass_besides > 0))
    rows = rows.at[:, opq : opq + NUM_TILE_TYPE].set(discard & opaque_besides)
    # A meld can be called only on a discard, so a row without a target has no call bits to split.

    # Calls on ``target``: the opaque variant only where it takes another copy than the plain one.
    t = jnp.clip(Tile.to_tile_type(rs.target), 0, NUM_TILE_TYPE - 1)
    pon_opaque = rows[:, Action.PON] & held[:, t] & (glass[:, t] >= 2)
    rows = rows.at[:, c.PON_OPAQUE].set(pon_opaque)
    for k, plain in enumerate(_CHI_PLAIN):
        low = t - k  # CHI_L: the target is the lowest of the run
        differs = jnp.zeros(n, dtype=jnp.bool_)
        for j in range(3):
            if j == k:
                continue
            u = jnp.clip(low + j, 0, NUM_TILE_TYPE - 1)
            differs = differs | (held[:, u] & (glass[:, u] >= 1))
        rows = rows.at[:, c.CHI_OPAQUE[k]].set(rows[:, plain] & differs)

    return state.replace(
        players=p.replace(legal_action_mask=rows),
        legal_action_mask=claims_open_to(rows, state.current_player, c),
    )


def claims_open_to(rows: Array, player: Array, constants) -> Array:
    """``mahjax.common.logic._claims_open_to`` with the opaque calls: each is offered when its plain
    call is (a legal opaque call implies a legal plain one)."""
    from mahjax.common.logic import _claims_open_to

    mask = _claims_open_to(rows, player)
    mask = mask.at[constants.PON_OPAQUE].set(mask[constants.PON_OPAQUE] & mask[Action.PON])
    for k, plain in enumerate(_CHI_PLAIN):
        mask = mask.at[constants.CHI_OPAQUE[k]].set(mask[constants.CHI_OPAQUE[k]] & mask[plain])
    return mask


# ------------------------------------------------------------------ what is public


def opaque_public(state) -> Array:
    """(34,) bool: the opaque copy of the type is face up on the table, in a river (called or
    not), in a meld, or as a revealed dora indicator. The same for every seat."""
    c = state.constants
    p = state.players
    rs = state.round_state
    seen = jnp.zeros(NUM_TILE_TYPE, dtype=jnp.int32)

    river_t = River.decode_tile(p.river).reshape(-1)
    keep = p.river_opaque.reshape(-1) & (river_t >= 0)
    seen = seen.at[jnp.where(keep, Tile.to_tile_type(river_t), 0)].add(keep.astype(jnp.int32))

    melds = p.melds.reshape(-1)
    bits = p.meld_opaque.reshape(-1).astype(jnp.int32)
    valid = ~Meld.is_empty(melds)
    chi_index = Meld._chi_index(Meld.action(melds))
    target = Meld.target(melds)
    low = jnp.where(chi_index >= 0, target - chi_index, target)
    for j in range(3):
        has = valid & (((bits >> j) & 1) == 1)
        seen = seen.at[jnp.where(has, jnp.clip(low + j, 0, NUM_TILE_TYPE - 1), 0)].add(has.astype(jnp.int32))

    k = jnp.arange(c.MAX_DORA_INDICATORS)
    indicator = rs.dora_indicators.astype(jnp.int32)
    shown = (indicator >= 0) & rs.deck_opaque[c.FIRST_DORA_INDICATOR_IX - 2 * k]
    seen = seen.at[jnp.where(shown, Tile.to_tile_type(indicator), 0)].add(shown.astype(jnp.int32))
    return seen > 0
