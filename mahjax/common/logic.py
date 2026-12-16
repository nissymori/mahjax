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


import dataclasses
import functools
from typing import Any, Literal, Optional, Tuple

import jax
import jax.numpy as jnp

from mahjax._src.types import Array, ArrayLike, PRNGKey
from mahjax.common import glass
from mahjax.common.action import Action
from mahjax.common.config import GameConfig
from mahjax.common.constants import FALSE, INITIAL_HAND_TILES, MAX_KANS_PER_ROUND, SENTINEL_TILE_ID, TILE_RANGE, TRUE
from mahjax.common.hand import Hand
from mahjax.common.meld import Meld
from mahjax.common.tile import River, Tile
from mahjax.common.yaku import Yaku

# Any game's state, e.g. ``mahjax.mahjong_4p.state.EnvState``: its class attribute
# ``constants`` sets the table the rules are played at.
State = Any

v_can_win = jax.vmap(
    jax.vmap(Hand.can_ron, in_axes=(None, 0)), in_axes=(0, None)
)  # For each player and tile, check if the player can win by RON


ACTION_KIND = jnp.zeros(Action.NUM_ACTION, dtype=jnp.int32)
ACTION_KIND = ACTION_KIND.at[: Tile.NUM_TILE_TYPE_WITH_RED].set(0)  # discard
ACTION_KIND = ACTION_KIND.at[Action.TSUMOGIRI].set(0)
ACTION_KIND = ACTION_KIND.at[Tile.NUM_TILE_TYPE_WITH_RED : Action.TSUMOGIRI].set(
    1
)  # closed_kan/added_kan
ACTION_KIND = ACTION_KIND.at[Action.RIICHI].set(2)
ACTION_KIND = ACTION_KIND.at[Action.RON].set(3)
ACTION_KIND = ACTION_KIND.at[Action.TSUMO].set(4)
ACTION_KIND = ACTION_KIND.at[Action.PON].set(5)
ACTION_KIND = ACTION_KIND.at[Action.PON_RED].set(5)
ACTION_KIND = ACTION_KIND.at[Action.OPEN_KAN].set(1)
ACTION_KIND = ACTION_KIND.at[Action.CHI_L : Action.CHI_R_RED + 1].set(6)
ACTION_KIND = ACTION_KIND.at[Action.PASS].set(7)
ACTION_KIND = ACTION_KIND.at[Action.KYUUSHU].set(8)
ACTION_KIND = ACTION_KIND.at[Action.DUMMY].set(9)

# Columns of the cached ``has_yaku`` / ``fan`` / ``fu``, shaped (NUM_PLAYERS, 2):
# the win on the tile now on offer (a discard or kan tile to ron, or the tile just
# drawn) and the tsumo on the tile the next draw will bring.
CURRENT_TILE = 0
NEXT_DRAW = 1


@functools.lru_cache(maxsize=None)
def _field_names(cls: type) -> frozenset:
    return frozenset(field.name for field in dataclasses.fields(cls))


def _replace_state(state: State, **updates) -> State:
    """Replace fields of ``state`` by name, wherever they live.

    ``legal_action_mask`` is every player's mask, shaped (NUM_PLAYERS, NUM_ACTION).
    When it or ``current_player`` changes, the env-level mask becomes the current
    player's row; ``_advance_to_next_decision`` then narrows it to the claims open
    to them.
    """
    # A class is hashable; mypy does not see that through Any.
    player_fields = _field_names(type(state.players))  # type: ignore[arg-type]
    round_fields = _field_names(type(state.round_state))  # type: ignore[arg-type]
    env_updates = {}
    player_updates = {}
    round_updates = {}
    for key, value in updates.items():
        if key in player_fields:
            player_updates[key] = value
        elif key in round_fields:
            round_updates[key] = value
        else:
            env_updates[key] = value
    if "legal_action_mask" in player_updates and jnp.ndim(player_updates["legal_action_mask"]) != 2:
        raise ValueError("legal_action_mask takes every player's mask, shaped (NUM_PLAYERS, NUM_ACTION)")

    players = state.players if not player_updates else state.players.replace(**player_updates)
    round_state = state.round_state if not round_updates else state.round_state.replace(**round_updates)
    if "legal_action_mask" in player_updates or "current_player" in env_updates:
        current_player = env_updates.get("current_player", state.current_player)
        env_updates["legal_action_mask"] = players.legal_action_mask[current_player]

    env_updates.setdefault("players", players)
    env_updates.setdefault("round_state", round_state)
    return state.replace(**env_updates)


def _make_state(state_cls: type, **updates) -> State:
    return _replace_state(state_cls(), **updates)


def _resolve_game_config(game_config: Optional[GameConfig]) -> GameConfig:
    return GameConfig() if game_config is None else game_config


def _apply_red_five_config(deck: Array, game_config: Optional[GameConfig] = None) -> Array:
    if _resolve_game_config(game_config).use_red_fives:
        return deck
    return Tile.to_tile_type(deck).astype(jnp.int8)


def _kan_moves_haitei(constants: Any) -> bool:
    """Whether a kan (or a kita) moves the haitei line up by one (王牌繰り): a static Python bool.
    True on every table but the transparent one, which has no dead wall to keep at 14 tiles: its
    round ends after the 70th draw from the wall, whatever the kans (``mahjax.transparent_4p``)."""
    return bool(getattr(constants, "KAN_MOVES_HAITEI", True))


def _live_wall_end_ix(state: State) -> jnp.ndarray:
    """Haitei line: last drawable wall index; ``last_deck_ix`` advances per kan (王牌繰り)."""
    return state.round_state.last_deck_ix.astype(jnp.int32)


def _live_wall_is_empty(state: State) -> Array:
    """No live-wall tile is left to draw: ``next_deck_ix`` has passed the haitei line."""
    return state.round_state.next_deck_ix < _live_wall_end_ix(state)


def _rinshan_ix(state: State, n_kan: Array) -> Array:
    """Wall index of the ``n_kan``-th replacement tile (0-based), drawn after a kan or a kita."""
    return jnp.int32(state.constants.RINSHAN_IX + n_kan)


def _replacements_drawn(state: State) -> Array:
    """Replacement tiles owed so far: one per kan, and one per kita on a table with kita."""
    n = state.players.n_kan.sum()
    if state.constants.HAS_KITA:
        n = n + state.players.kita.sum()
    return n


def _dora_indicator_ix(state: State, k: ArrayLike) -> ArrayLike:
    """Wall index of the ``k``-th dora indicator: 0 is the first, each kan adds one."""
    return state.constants.FIRST_DORA_INDICATOR_IX - 2 * k


def _ura_dora_indicator_ix(state: State, k: ArrayLike) -> ArrayLike:
    """Wall index of the ``k``-th ura dora indicator, the tile below the dora indicator."""
    return _dora_indicator_ix(state, k) - 1


def _deal_hands(deck: Array, num_players: int) -> Array:
    """Every player's starting hand, dealt from the end of the wall."""
    hand = jnp.zeros((num_players, Tile.NUM_TILE_TYPE_WITH_RED), dtype=jnp.int8)
    hand_ids = deck[-(INITIAL_HAND_TILES * num_players) :].reshape(num_players, INITIAL_HAND_TILES)

    def add_tiles(h, tiles):
        return h.at[tiles].add(1)

    return jax.vmap(add_tiles)(hand, hand_ids)


def _set_tile_type_action(mask: Array, tile_type: Array, value: Array) -> Array:
    tile_type = Tile.to_tile_type(tile_type)
    mask = mask.at[tile_type].set(value)
    return jax.lax.cond(
        Tile.is_tile_type_five(tile_type),
        lambda: mask.at[Tile.to_red(tile_type)].set(value),
        lambda: mask,
    )


def _set_hands(state: State, hand_with_red: Array) -> State:
    """Write every player's hand. ``hand`` is always ``hand_with_red`` with red fives counted as fives."""
    return _replace_state(state, hand=jax.vmap(Hand.to_34)(hand_with_red), hand_with_red=hand_with_red)


def _set_player_hand(state: State, player: Array, hand_with_red_row: Array) -> State:
    """Write one player's hand; see ``_set_hands``."""
    hand_with_red = state.players.hand_with_red.at[player].set(hand_with_red_row)
    hand = state.players.hand.at[player].set(Hand.to_34(hand_with_red_row))
    return _replace_state(state, hand=hand, hand_with_red=hand_with_red)


CHI_ACTIONS = jnp.array(
    [
        Action.CHI_L,
        Action.CHI_L_RED,
        Action.CHI_M,
        Action.CHI_M_RED,
        Action.CHI_R,
        Action.CHI_R_RED,
    ],
    dtype=jnp.int32,
)


def _special_abortive_draw_mask(state: State) -> Array:
    return state.constants.ZERO_MASK_2D.at[:, Action.KYUUSHU].set(TRUE)


def _trigger_special_abortive_draw(state: State) -> State:
    return _replace_state(
        state,
        legal_action_mask=_special_abortive_draw_mask(state),
        draw_next=FALSE,
        kan_declared=FALSE,
        is_abortive_draw_normal=FALSE,
    )


def _is_four_wind_draw(state: State) -> Array:
    """四風連打: every player's first discard is the same wind, and the first go-around
    was not interrupted. Checked at the dealer's second draw."""
    first_discards = River.decode_tile(state.players.river[:, 0])
    return (
        jnp.all(state.players.discard_counts > 0)
        & jnp.all(Tile.is_tile_four_wind(first_discards))
        & jnp.all(first_discards == first_discards[0])
        & _is_uninterrupted_first_turn(state, state.round_state.next_deck_ix)
    )


def _kan_limit_reached(state: State) -> Array:
    """The round's kans have reached ``MAX_KANS_PER_ROUND``: nobody may make another."""
    return state.players.n_kan.sum() >= MAX_KANS_PER_ROUND


def _is_four_kan_draw(state: State) -> Array:
    """四開槓: the round's kans have reached the limit, split between two or more players.
    One player's four kans are the four-kans yakuman instead."""
    return _kan_limit_reached(state) & ((state.players.n_kan > 0).sum() >= 2)


@jax.jit
def _yaku_lookahead(
    state: State,
    tile: Array,
    next_tile: Array,
    ron_dora_indicators: Optional[Array] = None,
    ron_ura_dora_indicators: Optional[Array] = None,
    use_red_fives: ArrayLike = jnp.bool_(True),
    double_wind_pair_fu: ArrayLike = 4,
) -> Tuple[Array, Array, Array]:
    """
    Judge every player's RON on ``tile`` and TSUMO on ``next_tile``, for the cached
    ``has_yaku`` / ``fan`` / ``fu``: column ``CURRENT_TILE`` holds the RON and
    ``NEXT_DRAW`` the TSUMO.
    ``ron_(ura_)dora_indicators`` score the RON with other indicators than the TSUMO:
    a robbed added kan is scored before the previous kan's indicator turns over.
    """
    ron_state = _replace_state(state, target=jnp.int8(tile))
    if ron_dora_indicators is not None:
        ron_state = _replace_state(
            ron_state,
            dora_indicators=ron_dora_indicators,
            ura_dora_indicators=ron_ura_dora_indicators,
        )
    tsumo_state = _replace_state(state, last_draw=jnp.int8(next_tile))
    num_players = state.constants.NUM_PLAYERS
    # One batched judge over every (player, column) pair.
    idx = jnp.arange(num_players * 2)
    player_idx = idx // 2
    is_ron_b = idx % 2 == CURRENT_TILE

    hand_b = state.players.hand_with_red[player_idx]

    def f(hand, player, is_ron):
        rs = jax.lax.cond(is_ron, lambda: ron_state, lambda: tsumo_state)
        return Yaku.judge(hand, is_ron, player, rs, use_red_fives=use_red_fives, double_wind_pair_fu=double_wind_pair_fu)

    yaku, fan, fu = jax.vmap(f)(hand_b, player_idx, is_ron_b)
    has_yaku = yaku.reshape(num_players, 2, -1).any(axis=-1)
    return (
        has_yaku,
        fan.reshape(num_players, 2).astype(jnp.int32),
        fu.reshape(num_players, 2).astype(jnp.int32),
    )


def _promote_next_draw_yaku(state: State, player: Array) -> State:
    """The tile ``player`` just drew is the one the look-ahead judged as their next draw."""
    players = state.players
    return _replace_state(
        state,
        has_yaku=players.has_yaku.at[player, CURRENT_TILE].set(players.has_yaku[player, NEXT_DRAW]),
        fan=players.fan.at[player, CURRENT_TILE].set(players.fan[player, NEXT_DRAW]),
        fu=players.fu.at[player, CURRENT_TILE].set(players.fu[player, NEXT_DRAW]),
    )


def _init(state_cls: type[Any], rng: PRNGKey, game_config: Optional[GameConfig] = None) -> State:
    """
    Initialize a game in a state of ``state_cls``, whose ``constants`` set the table.

    The state carries no rng: later rounds are dealt from the key passed to
    ``step``. Dealer and wall draw from independent subkeys, so the dealer is
    not a deterministic function of the wall.
    """
    config = _resolve_game_config(game_config)
    num_players = state_cls.constants.NUM_PLAYERS
    starting_points = config.starting_points
    if starting_points is None:
        starting_points = state_cls.constants.STARTING_POINTS
    dealer_key, wall_key = jax.random.split(rng)
    dealer = jnp.int8(jax.random.randint(dealer_key, (), 0, num_players))
    state = _make_state(
        state_cls,
        current_player=dealer,
        dealer=dealer,
        init_wind=_calc_wind(dealer, num_players),
        seat_wind=_calc_wind(dealer, num_players),
        score=jnp.full((num_players,), starting_points // 100, dtype=jnp.int32),
    )
    return _init_for_next_round(wall_key, state, game_config)


def _init_for_next_round(
    rng: PRNGKey,
    state: State,
    game_config: Optional[GameConfig] = None,
) -> State:
    """
    Initialize the state for the next round.
    """
    prepared = _prepare_next_round_assets(state, rng, game_config)
    return _init_for_next_round_from_prepared(state, prepared, game_config)


def _prepare_next_round_assets(
    state: State,
    rng: PRNGKey,
    game_config: Optional[GameConfig] = None,
) -> Tuple[Array, ...]:
    """Deal the next round's wall from ``rng`` (the key given to ``step``), for ``state``'s table.
    On a table with glass tiles a sixth item follows: the opaque flag of each wall position."""
    config = _resolve_game_config(game_config)
    constants = state.constants
    tile_ids = jax.random.permutation(rng, constants.TILE_IDS)
    deck = Tile.from_tile_id_to_tile(tile_ids).astype(jnp.int8)
    deck = _apply_red_five_config(deck, game_config)
    init_hand_with_red = _deal_hands(deck, constants.NUM_PLAYERS)
    init_hand = jax.vmap(Hand.to_34)(init_hand_with_red)
    face_down = jnp.full(constants.MAX_DORA_INDICATORS, SENTINEL_TILE_ID, dtype=jnp.int8)
    dora_indicators = face_down.at[0].set(deck[_dora_indicator_ix(state, 0)])
    ura_dora_indicators = (
        face_down.at[0].set(deck[_ura_dora_indicator_ix(state, 0)]) if config.enable_ura_dora else face_down
    )
    can_ron = v_can_win(init_hand, TILE_RANGE)
    if glass.has_glass(constants):
        opaque_flags = glass.deck_opaque(tile_ids, constants)
        return deck, dora_indicators, ura_dora_indicators, init_hand_with_red, can_ron, opaque_flags
    return deck, dora_indicators, ura_dora_indicators, init_hand_with_red, can_ron


def _init_for_next_round_from_prepared(
    state: State,
    prepared: Tuple[Array, ...],
    game_config: Optional[GameConfig] = None,
) -> State:
    last_player = jnp.int8(-1)
    deck, dora_indicators, ura_dora_indicators, init_hand_with_red, can_ron = prepared[:5]
    state = _replace_state(
        state,
        last_player=last_player,
        deck=deck,
        dora_indicators=dora_indicators,
        ura_dora_indicators=ura_dora_indicators,
    )
    state = _set_hands(state, init_hand_with_red)
    c_p = state.current_player
    new_tile = state.round_state.deck[state.round_state.next_deck_ix]
    new_tile_type = Tile.to_tile_type(new_tile)
    next_deck_ix = state.round_state.next_deck_ix - 1
    eval_state = _replace_state(state, last_draw=new_tile)
    # The full judge: ``judge_yakuman`` has no meld decomposition and counts every
    # three of a kind as a concealed pon. ``_tsumo`` adds the Blessing of Heaven
    # to the cached yakuman count (fu stays 0, as before) and pays it alone otherwise.
    _, fan, fu = Yaku.judge(
        state.players.hand_with_red[c_p],
        FALSE,
        c_p,
        eval_state,
        use_red_fives=_resolve_game_config(game_config).use_red_fives,
        double_wind_pair_fu=_resolve_game_config(game_config).double_wind_pair_fu,
    )
    hand_with_red = state.players.hand_with_red.at[c_p].set(Hand.add(state.players.hand_with_red[c_p], new_tile))
    # The mask reads ``can_win``, which is only written below.
    legal_action_mask_c_p = _mask_after_draw(
        _replace_state(state, can_win=can_ron), hand_with_red, c_p, new_tile, game_config
    )
    legal_action_mask_4p = state.constants.ZERO_MASK_2D.at[c_p, :].set(legal_action_mask_c_p)
    state = _replace_state(
        state,
        has_yaku=state.players.has_yaku.at[c_p, CURRENT_TILE].set(can_ron[c_p, new_tile_type]),
        fan=state.players.fan.at[c_p, CURRENT_TILE].set(jnp.where(fu == 0, fan, 0)),
        fu=state.players.fu.at[c_p, CURRENT_TILE].set(jnp.int32(0)),
        can_win=can_ron,
        legal_action_mask=legal_action_mask_4p,
        next_deck_ix=next_deck_ix,
        last_draw=new_tile,
        target=jnp.int8(-1),
    )
    state = _set_player_hand(state, c_p, hand_with_red[c_p])
    if glass.has_glass(state.constants):
        # The opaque copies of the dealt hands and of the dealer's first draw, then the masks.
        state = glass.split_masks(glass.on_deal(state, prepared[5], next_deck_ix + 1))
    return state


def _calc_wind(east_player: Array, num_players: int) -> Array:
    east_player = jnp.asarray(east_player, dtype=jnp.int32)
    players = jnp.arange(num_players, dtype=jnp.int32)
    return ((players - east_player) % num_players).astype(jnp.int8)


def _is_uninterrupted_first_turn(state: State, next_deck_ix: Array) -> Array:
    """Nobody has drawn twice and nobody has called or made a kan: the first go-around
    (第一巡) that nine terminals, double riichi and the blessings of heaven and earth need.
    ``next_deck_ix`` is the live-wall index right after the latest draw."""
    live_draws_made = state.constants.FIRST_DRAW_IDX - next_deck_ix
    uninterrupted = (live_draws_made <= state.constants.NUM_PLAYERS) & (state.players.meld_counts.sum() == 0)
    if state.constants.HAS_KITA:
        uninterrupted = uninterrupted & (state.players.kita.sum() == 0)  # a kita interrupts it too
    return uninterrupted


def _append_action_history(state: State, action: Array) -> State:
    """Record ``action`` in this round's action history and advance the cursor.

    The cursor is ``round_state.round_step``, which resets with the rest of
    ``RoundState`` at every round boundary. It must not be ``state.step_count``:
    that counter is incremented one layer up (``Mahjong4p.step``) and is carried
    across rounds by ``_start_next_round_or_end_game``, while ``action_history``
    itself is rebuilt empty each round. Indexing a per-round buffer with a
    hanchan-global counter walked past the end of the buffer, and JAX drops
    out-of-bounds scatters silently, so the observation saw an all -1 history for
    most of a game.

    PASS is not recorded. A declined call or ron is invisible at a real table, and
    a recorded PASS would tell the others that its seat could have called or won.

    Nor is RON, yet: while others who can ron the same tile are still to answer, a
    recorded RON would tell them how the ones before them did. ``_record_rons``
    writes the RONs once they all have.
    """
    action_i32 = jnp.asarray(action, dtype=jnp.int32)
    is_recorded = (action_i32 != Action.PASS) & (action_i32 != Action.RON)
    return _write_action_history(state, state.current_player, action_i32, is_recorded)


def _write_action_history(state: State, player: Array, action_i32: Array, is_recorded: Array) -> State:
    is_tsumogiri = action_i32 == Action.TSUMOGIRI
    is_discard = ((0 <= action_i32) & (action_i32 < Tile.NUM_TILE_TYPE_WITH_RED)) | is_tsumogiri
    history_action = jnp.where(is_tsumogiri, state.round_state.last_draw, action_i32)
    history_action = jnp.where(is_discard, history_action, action_i32).astype(jnp.int8)
    history_tsumogiri = jnp.where(
        is_discard,
        is_tsumogiri.astype(jnp.int8),
        jnp.int8(-1),
    )

    capacity = jnp.int32(state.round_state.action_history.shape[1])
    cursor = jnp.asarray(state.round_state.round_step, dtype=jnp.int32)
    # Clamp rather than let the scatter vanish: on overflow the newest action
    # overwrites the last slot and ``history_overflow`` records that it happened.
    idx = jnp.minimum(cursor, capacity - 1)

    action_history = state.round_state.action_history.at[0, idx].set(player)
    action_history = action_history.at[1, idx].set(history_action)
    action_history = action_history.at[2, idx].set(history_tsumogiri)
    return _replace_state(
        state,
        action_history=jnp.where(is_recorded, action_history, state.round_state.action_history),
        round_step=jnp.where(is_recorded, jnp.minimum(cursor + 1, capacity), cursor),
        history_overflow=state.round_state.history_overflow | (is_recorded & (cursor >= capacity)),
    )


def _step(
    state: State,
    action: Array,
    key: PRNGKey,
    game_config: Optional[GameConfig] = None,
    round_end: Literal["auto", "confirm"] = "auto",
) -> State:
    """Play ``action`` and advance to the next decision.

    ``round_end`` is the env's. Under ``"confirm"`` every seat plays DUMMY to end a
    round, so the dispatch table has the ``_next_round`` branch. Under ``"auto"``
    ``Mahjong4p.step`` deals the next round itself and DUMMY is never legal, so
    that branch is left out.
    """
    state = _append_action_history(state, action)
    state = _apply_action(state, action, key, game_config, round_end)
    return _advance_to_next_decision(state, game_config)


def _apply_action(
    state: State,
    action: Array,
    key: PRNGKey,
    game_config: Optional[GameConfig] = None,
    round_end: Literal["auto", "confirm"] = "auto",
    opaque_first: Array = FALSE,
) -> State:
    """Compute the state after each kind of action, then pick ``action``'s.

    ``opaque_first`` is read only on a table with glass tiles (``mahjax.common.glass``): the
    discard from the hand, the pon or the chi takes the opaque copy of a type before a glass one."""
    discard_state = _discard(state, action, game_config, opaque_first=opaque_first)
    kan_state = _kan(state, action, game_config)
    riichi_state = _riichi(state)
    ron_state = _ron(state, game_config)
    tsumo_state = _tsumo(state, game_config)
    pon_state = _pon(state, action, game_config, opaque_first=opaque_first)
    chi_state = (  # never legal without chi
        _chi(state, action, game_config, opaque_first=opaque_first) if state.constants.HAS_CHI else state
    )
    pass_state = _pass(state, game_config)
    prepared_next_round = _prepare_next_round_assets(state, key, game_config)
    special_next_round_state = _special_next_round(
        state,
        key,
        game_config,
        prepared_next_round=prepared_next_round,
    )
    if round_end == "confirm":
        next_round_state = _next_round(
            state,
            key,
            game_config,
            prepared_next_round=prepared_next_round,
        )
    else:
        next_round_state = state  # DUMMY: no-op; illegal under ``auto``, env.step catches it.
    branches = [
        lambda: discard_state,
        lambda: kan_state,
        lambda: riichi_state,
        lambda: ron_state,
        lambda: tsumo_state,
        lambda: pon_state,
        lambda: chi_state,
        lambda: pass_state,
        lambda: special_next_round_state,
        lambda: next_round_state,
    ]
    return jax.lax.switch(ACTION_KIND[action], branches)


def _advance_to_next_decision(
    state: State,
    game_config: Optional[GameConfig] = None,
) -> State:
    state = jax.lax.cond(
        state.round_state.draw_next & ~state.round_state.is_abortive_draw_normal,
        lambda: _draw(state, game_config),
        lambda: state,
    )
    state = jax.lax.cond(
        state.round_state.kan_declared
        & ~state.round_state.is_abortive_draw_normal
        & ~state.players.legal_action_mask[:, Action.RON].any(),
        lambda: _draw_rinshan(state, game_config),
        lambda: state,
    )
    state = jax.lax.cond(
        state.round_state.is_abortive_draw_normal & (state.round_state.dummy_count == 0) & ~state.terminated,
        lambda: _abortive_draw_normal(state, game_config),
        lambda: state,
    )
    # ``state.replace`` rather than ``_replace_state``: only the env-level mask is
    # narrowed, and the player's row keeps the calls still waiting there.
    return state.replace(
        legal_action_mask=_claims_open_to(state.players.legal_action_mask, state.current_player),
    )


def _draw(state: State, game_config: Optional[GameConfig] = None) -> State:
    """
    Draw a tile from the deck
    - Update the next drawn tile
    - Generate the legal action for the player who drew the tile
    - Accept the riichi
    - Update the furiten by pass
    - Update the is haitei flag
    """
    state = _accept_riichi(state, game_config)
    config = _resolve_game_config(game_config)
    c_p = state.current_player
    next_deck_ix = state.round_state.next_deck_ix - 1
    special_draw = FALSE
    if state.constants.HAS_FOUR_WIND_DRAW:
        special_draw = special_draw | _is_four_wind_draw(state)
    if state.constants.HAS_FOUR_RIICHI_DRAW:
        special_draw = special_draw | state.players.riichi.all()  # 四家立直: every player is in riichi
    is_special_abortive_draw = config.enable_special_abortive_draw & special_draw
    special_state = _trigger_special_abortive_draw(state)
    is_haitei = state.round_state.next_deck_ix == _live_wall_end_ix(state)
    new_tile = state.round_state.deck[state.round_state.next_deck_ix]
    hand_with_red = state.players.hand_with_red.at[c_p].set(
        Hand.add(state.players.hand_with_red[c_p], new_tile)
    )
    # ``is_haitei`` is a property of the newly drawn state. The action mask must
    # see that updated flag so last-live-wall tsumo is legal even for open hands.
    draw_eval_state = _replace_state(state, is_haitei=is_haitei)
    legal_action_mask_c_p = jax.lax.select(
        state.players.riichi[c_p],
        _mask_after_draw_in_riichi(draw_eval_state, hand_with_red, c_p, new_tile),
        _mask_after_draw(draw_eval_state, hand_with_red, c_p, new_tile, game_config),
    )
    legal_action_mask_4p = state.players.legal_action_mask.at[c_p, :].set(legal_action_mask_c_p)
    normal_state = _replace_state(
        _clear_furiten_by_pass(_promote_next_draw_yaku(state, c_p), c_p),
        target=jnp.int8(-1),
        next_deck_ix=next_deck_ix,
        last_draw=new_tile,
        legal_action_mask=legal_action_mask_4p,
        is_haitei=is_haitei,
        draw_next=FALSE,
    )
    normal_state = _set_player_hand(normal_state, c_p, hand_with_red[c_p])
    if glass.has_glass(state.constants):
        normal_state = glass.on_draw(normal_state, c_p, state.round_state.next_deck_ix)
    return jax.lax.cond(
        is_special_abortive_draw,
        lambda: special_state,
        lambda: normal_state,
    )


def _mask_after_draw(
    state: State,
    hand: Array,
    c_p: Array,
    new_tile: Array,
    game_config: Optional[GameConfig] = None,
    *,
    live_draws_left: Optional[Array] = None,
) -> Array:
    """
    Legal action mask for the player who drew a tile
    - Set discardable tiles
    - Set if the player can play CLOSED_KAN or ADDED_KAN
    - Set if the player can declare RIICHI
    - Set if the player can win by TSUMO

    ``live_draws_left`` is the number of live-wall draws still available
    AFTER the tile being decided on. Default None derives it for the normal
    ``_draw`` call site, which builds this mask with the PRE-decrement
    ``next_deck_ix`` (the drawn tile is already in hand), so the count is
    ``next_deck_ix - live_wall_end``. The rinshan call site draws from the
    dead wall with ``last_deck_ix`` already advanced, so it passes its own
    count explicitly.
    """
    config = _resolve_game_config(game_config)
    new_tile_type = Tile.to_tile_type(new_tile)
    tiles_ok = (hand[c_p] > 0).astype(jnp.bool_)
    tiles_ok = tiles_ok.at[new_tile].set(hand[c_p, new_tile] >= 2)
    mask = state.constants.ZERO_MASK_1D.at[: Tile.NUM_TILE_TYPE_WITH_RED].set(tiles_ok)
    mask = mask.at[Action.TSUMOGIRI].set(TRUE)
    cannot_kan = _kan_limit_reached(state)
    tile_types = jnp.arange(Tile.NUM_TILE_TYPE, dtype=jnp.int32)
    can_kan = jax.vmap(
        lambda tile_type: (
            Hand.can_closed_kan(hand[c_p], tile_type)
            | (
                Hand.can_added_kan(hand[c_p], tile_type)
                & (state.players.pon[(c_p, tile_type)] > 0)
            )
        )
        & ~state.round_state.is_haitei
        & ~cannot_kan
    )(tile_types)
    mask = mask.at[Tile.NUM_TILE_TYPE_WITH_RED : Action.TSUMOGIRI].set(can_kan)
    # 残りツモが ``MIN_LIVE_DRAWS_FOR_RIICHI`` 回**未満**のときは立直不可。この判定は宣言者の摸打**後**に
    # 山へ残る枚数で数える。normal draw ではこのマスクが next_deck_ix 減算前に
    # 作られる（摸った牌はもう手牌にある）ので残りは ``next - live_wall_end``
    # ちょうど——UI の ``Rules.remaining_draws`` と同じ ``next - last + 1``（局間
    # 用の式）をここに使うと摸った牌を二重に数えて残り 3 枚でも立直が通り、
    # mjai 互換エンジン（libriichi / riichienv）は全てそれをチョンボにする。
    if live_draws_left is None:
        live_draws_left = state.round_state.next_deck_ix - _live_wall_end_ix(state)
    min_live_draws = config.riichi_min_live_draws
    if min_live_draws is None:
        min_live_draws = state.constants.MIN_LIVE_DRAWS_FOR_RIICHI
    no_next_draw = live_draws_left < min_live_draws
    # 供託を払えない持ち点 1000 点未満も立直不可（score は 100 点単位）。``riichi_needs_1000`` が
    # False のルール（トビのない卓）では持ち点によらず立直できる。
    cannot_afford_stick = FALSE
    if config.riichi_needs_1000:
        cannot_afford_stick = state.round_state.score[c_p] < state.constants.RIICHI_BET_SCORE
    can_riichi = jnp.where(
        state.players.riichi[c_p]
        | ~state.players.is_hand_concealed[c_p]
        | no_next_draw
        | cannot_afford_stick,
        FALSE,
        Hand.can_riichi(hand[c_p]),
    )
    mask = mask.at[Action.RIICHI].set(can_riichi)
    if state.constants.HAS_KITA:
        # A north in hand can be set aside, but not on the haitei draw.
        north = state.constants.NORTH
        mask = mask.at[state.constants.KITA_ACTION].set((hand[c_p, north] > 0) & ~state.round_state.is_haitei)
    can_tsumo = state.players.can_win[c_p, new_tile_type]
    _can_after_kan = state.round_state.can_after_kan
    _is_haitei = state.round_state.is_haitei
    _has_yaku = state.players.has_yaku[c_p, NEXT_DRAW]
    mask = mask.at[Action.TSUMO].set(
        can_tsumo
        & (state.players.is_hand_concealed[c_p] | _can_after_kan | _is_haitei | _has_yaku)
    )
    can_kyuushu = (
        config.enable_special_abortive_draw
        & Hand.can_kyuushu(hand[c_p])
        & _is_uninterrupted_first_turn(state, state.round_state.next_deck_ix - 1)
    )
    mask = mask.at[Action.KYUUSHU].set(can_kyuushu)
    return mask


def _mask_after_draw_in_riichi(
    state: State, hand: Array, c_p: Array, new_tile: Array
) -> Array:
    """
    Legal action mask for the player who drew a tile and declared RIICHI
    - Set if the player can play CLOSED_KAN
    - Set if the player can win by TSUMO
    """
    new_tile_type = Tile.to_tile_type(new_tile)
    mask = state.constants.ZERO_MASK_1D.at[Action.TSUMOGIRI].set(TRUE)
    can_closed_kan = (
        Hand.can_closed_kan_after_riichi(hand[c_p], new_tile_type, state.players.can_win[c_p])
        & ~state.round_state.is_haitei
        & ~_kan_limit_reached(state)  # riichi does not lift the kan limit
    )
    mask = mask.at[Tile.NUM_TILE_TYPE_WITH_RED + new_tile_type].set(can_closed_kan)
    mask = mask.at[Action.TSUMO].set(state.players.can_win[c_p, new_tile_type])
    if state.constants.HAS_KITA:
        # In riichi only a north just drawn can be set aside.
        kita_ok = (new_tile_type == state.constants.NORTH) & ~state.round_state.is_haitei
        mask = mask.at[state.constants.KITA_ACTION].set(kita_ok)
    return mask


def _discard(
    state: State, tile: Array, game_config: Optional[GameConfig] = None, *, opaque_first: Array = FALSE
) -> State:
    """
    Discard a tile from the hand and update the state
    - Move the discarded tile to the river
    - Calculate YAKU for the discarded tile and the next drawn tile
    - Calculate the legal action for OTHER players (melds and RON)
    - Update furiten by discard
    - Disable AfterKan and Ippatsu
    - If the player can meld, set the next player (RON > KAN, PON > CHI)
    - Check if the game is ended (abortive_draw_normal (流局))
    - With glass tiles, the kind that leaves the hand (``opaque_first``; ``mahjax.common.glass``)
    """
    # An open or added kan's new indicator turns over with the kanner's discard, so a ron on it counts.
    state = _reveal_pending_kan_dora(state, game_config)
    c_p = state.current_player
    config = _resolve_game_config(game_config)
    had_after_kan = state.round_state.can_after_kan
    is_tsumogiri = tile == Action.TSUMOGIRI
    tile = jnp.where(tile == Action.TSUMOGIRI, state.round_state.last_draw, tile)
    is_riichi = state.players.riichi_declared[c_p]
    river_ix = state.players.discard_counts[c_p]
    if glass.has_glass(state.constants):
        took_opaque = glass.discard_kind(state, c_p, tile, is_tsumogiri, opaque_first)
    river = River.add_discard(
        state.players.river, tile, c_p, state.players.discard_counts[c_p], is_tsumogiri, is_riichi
    )
    n_river = state.players.discard_counts.at[c_p].add(1)
    hand_with_red_row = Hand.sub(state.players.hand_with_red[c_p], tile)
    if glass.has_glass(state.constants):
        state = glass.apply_discard(state, c_p, tile, took_opaque, river_ix)
    state = _replace_state(
        state,
        last_draw=jnp.int8(-1),
        river=river,
        discard_counts=n_river,
        has_nagashi_mangan=state.players.has_nagashi_mangan.at[c_p].set(
            state.players.has_nagashi_mangan[c_p] & Tile.is_yaochu(tile)
        ),
    )
    state = _set_player_hand(state, c_p, hand_with_red_row)
    next_tile = state.round_state.deck[state.round_state.next_deck_ix]
    has_yaku, fan, fu = _yaku_lookahead(
        state, tile, next_tile, use_red_fives=config.use_red_fives, double_wind_pair_fu=config.double_wind_pair_fu
    )
    can_win = jax.vmap(Hand.can_ron, in_axes=(None, 0))(state.players.hand[c_p], TILE_RANGE)
    is_furiten_by_river = jax.vmap(_is_waiting_tile, in_axes=(None, 0))(
        can_win, River.decode_tile(river[c_p])
    ).any()
    state = _replace_state(
        state,
        has_yaku=has_yaku,
        fan=fan,
        fu=fu,
        can_win=state.players.can_win.at[c_p].set(can_win),
        furiten_by_discard=state.players.furiten_by_discard.at[c_p].set(is_furiten_by_river),
        ippatsu=state.players.ippatsu.at[c_p].set(FALSE),
    )
    legal_action_mask_4p = jax.vmap(
        functools.partial(_mask_after_discard, game_config=game_config), in_axes=(None, 0, 0, None)
    )(
        state, state.players.hand_with_red, jnp.arange(state.constants.NUM_PLAYERS), tile
    )
    legal_action_mask_4p = legal_action_mask_4p.at[c_p, :].set(
        FALSE
    )  # Set the legal action for the player who discarded the tile to False
    # A hand this tile completes without a yaku is not offered RON, but letting the win go by still makes it furiten.
    missed_win = (
        (jnp.arange(state.constants.NUM_PLAYERS) != c_p)
        & state.players.can_win[:, Tile.to_tile_type(tile)]
        & ~legal_action_mask_4p[:, Action.RON]
    )
    state = _replace_state(state, furiten_by_pass=state.players.furiten_by_pass | missed_win)
    # 三家和 (triple ron) is decided in ``_ron`` itself when the third player
    # actually declares RON. Counting RON candidates pre-emptively here would
    # mis-fire when one of the three candidates ends up passing.
    is_four_kan_draw = config.enable_special_abortive_draw & had_after_kan & _is_four_kan_draw(state)
    # After the fourth kan only a ron can take the discard; unclaimed, the round is drawn.
    legal_action_mask_4p = jnp.where(
        is_four_kan_draw,
        state.constants.ZERO_MASK_2D.at[:, Action.RON].set(legal_action_mask_4p[:, Action.RON]),
        legal_action_mask_4p,
    )

    next_meld_player, can_any = _next_meld_player(
        legal_action_mask_4p, c_p
    )  # Set the next player
    no_ron_player = jnp.logical_not(legal_action_mask_4p[:, Action.RON].any())
    no_meld_player = jnp.logical_not(can_any)
    # Check if the game is ended (abortive_draw_normal)
    is_abortive_draw_normal = _live_wall_is_empty(state)
    state = _replace_state(
        state,
        can_after_kan=FALSE,
        is_haitei=state.round_state.is_haitei | is_abortive_draw_normal,
    )
    state = jax.lax.cond(
        is_four_kan_draw & no_ron_player,
        lambda: _trigger_special_abortive_draw(
            # A riichi declared on this discard stands, and its stick stays on the table.
            _accept_riichi(
                _replace_state(state, last_player=jnp.int8(c_p), target=jnp.int8(tile)), game_config
            )
        ),
        lambda: jax.lax.cond(
            no_meld_player | (is_abortive_draw_normal & no_ron_player),
            lambda: _replace_state(state,   # type:ignore
                current_player=jnp.int8(_next_seat(c_p, state.constants.NUM_PLAYERS)),
                last_player=jnp.int8(c_p),
                target=jnp.int8(-1),
                draw_next=TRUE,
                is_abortive_draw_normal=is_abortive_draw_normal,
            ),
            lambda: _replace_state(state,   # type:ignore
                current_player=jnp.int8(next_meld_player),
                last_player=jnp.int8(c_p),
                target=jnp.int8(tile),
                legal_action_mask=legal_action_mask_4p.at[
                    next_meld_player, Action.PASS
                ].set(
                    TRUE
                ),  # Add the pass action to the legal action
                draw_next=FALSE,
            ),
        ),
    )
    return state


def _mask_after_discard(
    state: State, hand: Array, c_p: Array, tile: Array, game_config: Optional[GameConfig] = None
) -> Array:
    """
    Legal action mask for the player who discarded a tile
    - For melds (CHI, PON, OPEN_KAN)
    - For RON
    """
    # ``Houtei`` is the final discard before exhaustive draw. Normal last-tile
    # draws propagate via ``is_haitei``; after-kan discard chains can also be
    # the final discard once the live wall is exhausted, so we detect that here.
    haitei = state.round_state.is_haitei | _live_wall_is_empty(state)
    riichi = state.players.riichi[c_p]
    discarder = state.current_player
    src = _seats_after(discarder, c_p, state.constants.NUM_PLAYERS)
    cannot_meld = riichi | haitei
    cannot_kan = _kan_limit_reached(state)
    # CHI only from the player on the left, who discards just before.
    if state.constants.HAS_CHI:
        chi_mask = _mask_for_chi(state, hand, tile, game_config) & ~cannot_meld & (src == state.constants.NUM_PLAYERS - 1)
    else:
        chi_mask = state.constants.ZERO_MASK_1D
    pm_mask = _mask_for_pon_open_kan(state, hand, tile, cannot_kan) & ~cannot_meld
    can_ron = state.players.can_win[c_p, Tile.to_tile_type(tile)]
    has_yaku = state.players.has_yaku[c_p, CURRENT_TILE]
    ron_ok = ((has_yaku | haitei) & can_ron) & ~_is_furiten(state)[c_p]
    # Combine the 1D mask and expand it to 4×NUM_ACTION
    mask = chi_mask | pm_mask
    mask = mask.at[Action.RON].set(ron_ok)
    return mask


def _discard_tile_mask_after_chi(
    hand_after_chi: Array, target: Array, action: Array, suji_kuikae_allowed: bool = False
) -> Array:
    """
    Tile-type discard mask after CHI with kuikae (swap-calling) prohibited.
    - ``hand_after_chi`` is the caller's hand (with red) after the CHI meld is removed.
    - Prohibit the called tile type (現物), and the swap-calling tile type at the other end of the
      sequence (筋) if any, unless ``suji_kuikae_allowed`` (a static bool).
    """
    tile_mask = hand_after_chi > 0
    if not suji_kuikae_allowed:
        prohibitive_tile_type = Meld.prohibitive_tile_type_after_chi(action, target)
        tile_mask = jax.lax.cond(
            prohibitive_tile_type >= 0,
            lambda: _set_tile_type_action(tile_mask, prohibitive_tile_type, FALSE),
            lambda: tile_mask,
        )
    tile_mask = _set_tile_type_action(tile_mask, Tile.to_tile_type(target), FALSE)
    return tile_mask


def _mask_for_chi(state: State, hand: Array, tile: Array, game_config: Optional[GameConfig] = None) -> Array:
    """
    - Check if the player can play CHI with the target tile
    - A CHI is legal only when at least one discard remains after the kuikae
      restrictions; otherwise it would produce an active state with an all-false
      legal action mask (see issue #61).
    """

    suji_kuikae_allowed = _resolve_game_config(game_config).allow_suji_kuikae

    def _can_chi_and_discard(action: Array) -> Array:
        can_chi = Hand.can_chi(hand, tile, action)
        has_discard = jax.lax.cond(
            can_chi,
            lambda: _discard_tile_mask_after_chi(
                Hand.chi(hand, tile, action), tile, action, suji_kuikae_allowed
            ).any(),
            lambda: FALSE,
        )
        return can_chi & has_discard

    chi_results = jax.vmap(_can_chi_and_discard)(CHI_ACTIONS)
    legal_action_mask = state.constants.ZERO_MASK_1D.at[CHI_ACTIONS].set(chi_results)
    return legal_action_mask


def _mask_for_pon_open_kan(state: State, hand: Array, tile: Array, cannot_kan: Array) -> Array:
    """
    - Check if the player can play PON or OPEN_KAN with the target tile
    """
    legal_action_mask = state.constants.ZERO_MASK_1D
    legal_action_mask = legal_action_mask.at[Action.PON].set(Hand.can_no_red_pon(hand, tile))
    legal_action_mask = legal_action_mask.at[Action.PON_RED].set(Hand.can_red_pon(hand, tile))
    legal_action_mask = legal_action_mask.at[Action.OPEN_KAN].set(Hand.can_open_kan(hand, tile) & ~cannot_kan)
    return legal_action_mask


def _seats_after(players: Array, player: Array, num_players: int) -> Array:
    """How many seats after ``player`` each of ``players`` sits, in turn order. As a meld's
    ``src``, it says where the claimed tile came from: ``NUM_PLAYERS - 1`` is the left."""
    return (players - player) % num_players


def _next_seat(player: Array, num_players: int) -> Array:
    """The player whose turn comes after ``player``'s."""
    return (player + 1) % num_players


def _next_ron_player(legal_action_mask_4p: Array, discarded_player: Array) -> Tuple[Array, Array]:
    """
    - Check if the player can play RON with the target tile
    - If multiple players can play RON, prioritize the player who is closest to the discarded player
    Example:
        discarded_player = 1, legal_action_mask_4p = [True, False, True, False]
        return 2

    """
    can_ron = (
        legal_action_mask_4p[:, Action.RON] > 0
    )  # Whether each player can play RON
    can_any_ron = can_ron.any()
    # Calculate the distance from the discarded player and prioritize the player who is closest to the discarded player
    num_players = legal_action_mask_4p.shape[0]
    distance = _seats_after(jnp.arange(num_players), discarded_player, num_players)
    distance = jnp.where(can_ron, distance, jnp.inf)
    idx = jnp.argmin(distance)
    return idx, can_any_ron


def _next_meld_player(legal_action_mask_4p: Array, discarded_player: Array) -> Tuple[Array, Array]:
    """
    Set the next player from the legal action for melding.
    - Set the next player from the legal action (RON > OPEN_KAN, PON > CHI)
    - Prioritize the player who is the closest to the discarded player if multiple players can play RON
    - Used in _discard() to set the next player for melding
    """
    can_chi = (
        legal_action_mask_4p[:, Action.CHI_L : Action.CHI_R_RED + 1].sum(axis=1) > 0
    )  # (4,)
    can_pon = (legal_action_mask_4p[:, Action.PON] | legal_action_mask_4p[:, Action.PON_RED]) > 0  # (4,)
    can_open_kan = legal_action_mask_4p[:, Action.OPEN_KAN] > 0  # (4,)
    can_ron = legal_action_mask_4p[:, Action.RON] > 0  # (4,)

    can_any = jnp.any(
        jnp.stack([can_chi, can_pon, can_open_kan, can_ron], axis=1), axis=1
    )
    # Priority: RON > OPEN_KAN > PON > CHI > NONE
    priority = jnp.where(
        can_ron,
        3,
        jnp.where(can_open_kan, 2, jnp.where(can_pon, 1, jnp.where(can_chi, 0, -1))),
    )
    idx = jnp.argmax(priority)
    can_multiple_ron = can_ron.sum() > 1

    # If multiple players can play RON, prioritize the player who is the closest to the discarded player
    def ron_case():
        num_players = legal_action_mask_4p.shape[0]
        distance = _seats_after(jnp.arange(num_players), discarded_player, num_players)
        # Set the distance of the players who cannot play RON to infinity
        distance = jnp.where(can_ron, distance, jnp.inf)
        return jnp.argmin(distance)

    idx = jnp.where(can_multiple_ron, ron_case(), idx)
    return idx, can_any.any()


def _claims_open_to(legal_action_mask_4p: Array, player: Array) -> Array:
    """
    The part of the player's row they may answer now.
    - Every call on a discard is heard before one is carried out, so RON > PON, OPEN_KAN > CHI holds across players
    - A PON or OPEN_KAN waits while another player can still RON; a CHI also waits while another player can still PON or OPEN_KAN
    - A player who can RON answers RON or PASS before any call of their own, whoever else can claim the tile
    - A waiting call stays in ``legal_action_mask_4p`` and is offered once the claims above it are passed
    """
    others = jnp.arange(legal_action_mask_4p.shape[0]) != player
    other_ron = (legal_action_mask_4p[:, Action.RON] & others).any()
    other_pon = (legal_action_mask_4p[:, Action.PON : Action.OPEN_KAN + 1].any(axis=1) & others).any()
    mask = legal_action_mask_4p[player]
    mask = mask.at[Action.PON : Action.OPEN_KAN + 1].set(mask[Action.PON : Action.OPEN_KAN + 1] & ~other_ron)
    mask = mask.at[Action.CHI_L : Action.CHI_R_RED + 1].set(
        mask[Action.CHI_L : Action.CHI_R_RED + 1] & ~(other_ron | other_pon)
    )
    # Otherwise the prompt would say whether anyone else can ron or pon the tile,
    # and in a double ron whether the player before this one declared RON.
    ron_or_pass = jnp.zeros_like(mask).at[Action.RON].set(TRUE).at[Action.PASS].set(TRUE)
    return jnp.where(mask[Action.RON], mask & ron_or_pass, mask)


def _append_meld(state: State, meld: Array, player: Array) -> State:
    """
    Append the meld to the state
    """
    melds = state.players.melds.at[(player, state.players.meld_counts[player])].set(meld)
    n_meld = state.players.meld_counts.at[player].add(1)
    return _replace_state(state, melds=melds, meld_counts=n_meld)  # type:ignore


def _accept_riichi(state: State, game_config: Optional[GameConfig] = None) -> State:
    """
    Accept the RIICHI
    - Set the RIICHI flag
    - Subtract the score of the player who accepted the RIICHI
    - Provide rewards
    - Update the kyotaku
    - Set the Ippatsu flag, if ippatsu is in play
    - Check if the player has Double Riichi
    """
    config = _resolve_game_config(game_config)
    l_p = state.round_state.last_player
    already_riichi = state.players.riichi[l_p]  # Whether the player has already RIICHI
    has_l_p_riichi_declared = jnp.logical_and(
        jnp.logical_not(already_riichi), state.players.riichi_declared[l_p]
    )
    _score = state.round_state.score.at[l_p].add(
        has_l_p_riichi_declared * -state.constants.RIICHI_BET_SCORE
    )  # Subtract the score of the player who accepted the RIICHI
    rewards = (
        jnp.zeros_like(state.rewards).at[l_p].set(has_l_p_riichi_declared * -state.constants.RIICHI_BET_SCORE)
    )  # Rewards for the player who accepted the RIICHI
    _kyotaku = state.round_state.kyotaku + jnp.int8(has_l_p_riichi_declared)
    riichi = state.players.riichi.at[l_p].set(has_l_p_riichi_declared)
    is_ippatsu = jnp.where(
        has_l_p_riichi_declared, TRUE if config.enable_ippatsu else FALSE, state.players.ippatsu[l_p]
    )

    is_double_riichi = _is_uninterrupted_first_turn(state, state.round_state.next_deck_ix)
    is_double_riichi = jnp.where(
        has_l_p_riichi_declared, is_double_riichi, state.players.double_riichi[l_p]
    )
    state = jax.lax.cond(
        already_riichi,
        lambda: state,
        lambda: _replace_state(state,
            riichi=riichi,
            riichi_declared=state.players.riichi_declared.at[l_p].set(FALSE),
            score=jnp.int32(_score),
            rewards=rewards,
            kyotaku=_kyotaku,
            double_riichi=state.players.double_riichi.at[l_p].set(is_double_riichi),
            ippatsu=state.players.ippatsu.at[l_p].set(
                is_ippatsu
            ),  # Enable Ippatsu for the player who accepted the RIICHI
        ),
    )
    return state


def _is_waiting_tile(can_ron: Array, tile: Array) -> Array:
    """
    Check if the tile is a waiting tile
    """
    tile_type = Tile.to_tile_type(tile)
    return (tile != -1) & can_ron[tile_type]


def _is_furiten(state: State) -> Array:
    """Every player's furiten, shaped (NUM_PLAYERS,): by their own discards or by a win let go."""
    return state.players.furiten_by_discard | state.players.furiten_by_pass


def _reveal_pending_kan_dora(state: State, game_config: Optional[GameConfig] = None) -> State:
    """
    Turn over the new indicator of an open or added kan if it is still face down
    - A closed kan turns its indicator over at once in ``_kan``
    - An open or added kan's waits for the kanner's discard or next kan, and while it waits ``n_kan_doras`` is one behind the completed kans
    """
    return jax.lax.cond(
        state.round_state.n_kan_doras.astype(jnp.int32) < state.players.n_kan.sum().astype(jnp.int32),
        lambda s: _turn_over_kan_dora(s, game_config),
        lambda s: s,
        state,
    )


def _turn_over_kan_dora(state: State, game_config: Optional[GameConfig] = None) -> State:
    """Turn over the next kan-dora indicator; its ura dora is the tile below it.
    ``n_kan_doras`` counts the kans whose indicator is due even when kan dora or ura
    dora is not in play, and then the indicator stays face down."""
    config = _resolve_game_config(game_config)
    k = state.round_state.n_kan_doras + 1
    updates = {"n_kan_doras": k}
    if config.enable_kan_dora:
        updates["dora_indicators"] = state.round_state.dora_indicators.at[k].set(
            state.round_state.deck[_dora_indicator_ix(state, k)]
        )
        if config.enable_ura_dora:
            updates["ura_dora_indicators"] = state.round_state.ura_dora_indicators.at[k].set(
                state.round_state.deck[_ura_dora_indicator_ix(state, k)]
            )
    return _replace_state(state, **updates)


def _draw_rinshan(state: State, game_config: Optional[GameConfig] = None):
    """
    Process when a KAN is Accepted
    - Disable Ippatsu
    - Disable Double Riichi
    - Update the last deck index (王牌の繰り / 海底位置の調整; 本手牌の next は進めない)
    - Disable the kan flag
    - Draw the rinshan tile
    - Calculate legal_action_mask for the player who drew the tile
    - Set the AfterKan flag (嶺上開花)

    大明槓・加槓の槓ドラはここでもめくらず、その打牌か続く槓でめくる（``_reveal_pending_kan_dora``）。
    暗槓は槍槓がないため ``_kan`` で槓ドラを先にめくる（``n_kan_doras > n_kan.sum()`` の間だけ一時的に不整合）。
    """
    # A previous open or added kan's indicator turns over just before this rinshan draw,
    # once no one has robbed the added kan that led here (see ``_kan``).
    state = _reveal_pending_kan_dora(state, game_config)
    c_p = state.current_player
    n_kan = state.players.n_kan.sum()
    rinshan_ix = _rinshan_ix(state, _replacements_drawn(state))
    rinshan_tile = state.round_state.deck[rinshan_ix]
    kan_dora_pre_flipped = state.round_state.n_kan_doras.astype(jnp.int32) > n_kan.astype(
        jnp.int32
    )
    # The haitei line moves with the kan, except on a table without a dead wall (the transparent table).
    haitei_step = 1 if _kan_moves_haitei(state.constants) else 0

    def _after_open_or_added_kan(s: State) -> State:
        return _replace_state(
            s,
            ippatsu=jnp.zeros_like(s.players.ippatsu),
            can_after_kan=TRUE,
            n_kan=s.players.n_kan.at[c_p].add(1),
            kan_declared=FALSE,
            last_deck_ix=s.round_state.last_deck_ix + haitei_step,
        )

    def _after_kan_dora_already_done(s: State) -> State:
        return _replace_state(
            s,
            ippatsu=jnp.zeros_like(s.players.ippatsu),
            can_after_kan=TRUE,
            n_kan=s.players.n_kan.at[c_p].add(1),
            kan_declared=FALSE,
        )

    state = jax.lax.cond(
        kan_dora_pre_flipped, _after_kan_dora_already_done, _after_open_or_added_kan, state
    )
    if _resolve_game_config(game_config).kan_dora_at_once:
        # Nobody robbed the open or added kan: it stands, and its indicator turns over before the
        # replacement tile is drawn (即乗り). A closed kan's is already up.
        state = _reveal_pending_kan_dora(state, game_config)
    state = _draw_replacement(state, rinshan_tile, game_config)
    if glass.has_glass(state.constants):
        state = glass.on_draw(state, c_p, rinshan_ix)
    return state


def _draw_replacement(state: State, rinshan_tile: Array, game_config: Optional[GameConfig] = None) -> State:
    """The current player draws ``rinshan_tile`` from the dead wall, after a kan or a kita."""
    c_p = state.current_player
    # Rinshan draws come from the dead wall and never qualify as Haitei.
    is_haitei = FALSE
    hand_with_red = state.players.hand_with_red.at[c_p].set(
        Hand.add(state.players.hand_with_red[c_p], rinshan_tile)
    )
    # ``can_win`` caches waits for a 13-tile hand before the winning tile is added.
    # Normal draws reuse values computed on the previous discard boundary; rinshan
    # draws need the same convention using the post-kan 13-tile hand.
    can_ron = jax.vmap(Hand.can_ron, in_axes=(None, 0))(state.players.hand[c_p], TILE_RANGE)
    state = _replace_state(state, can_win=state.players.can_win.at[c_p].set(can_ron))
    is_riichi = state.players.riichi[c_p]
    # For the masks only: a kan moves a live-wall tile to the dead wall, so once the
    # live wall is empty this rinshan tile cannot be kanned, just like a haitei tile.
    draw_eval_state = _replace_state(state, is_haitei=_live_wall_is_empty(state))
    legal_action_mask_c_p = jax.lax.cond(
        is_riichi,
        lambda: _mask_after_draw_in_riichi(draw_eval_state, hand_with_red, c_p, rinshan_tile),
        # Rinshan comes off the dead wall: next_deck_ix is untouched and
        # last_deck_ix has already advanced (王牌繰り above), so the live
        # draws remaining after this draw is the between-turns count.
        lambda: _mask_after_draw(
            draw_eval_state, hand_with_red, c_p, rinshan_tile, game_config,
            live_draws_left=state.round_state.next_deck_ix
            - _live_wall_end_ix(state) + 1),
    )
    legal_action_mask_4p = state.players.legal_action_mask.at[c_p, :].set(
        legal_action_mask_c_p
    )  # Update the legal action for the player who drew the tile
    normal_state = _replace_state(
        _promote_next_draw_yaku(state, c_p),
        last_draw=rinshan_tile,
        legal_action_mask=legal_action_mask_4p,
        is_haitei=is_haitei,
    )
    return _set_player_hand(normal_state, c_p, hand_with_red[c_p])


def _kan(state: State, action, game_config: Optional[GameConfig] = None):
    """
    Process when a KAN is Declared
    - Process the KAN
    - Calculate YAKU for the Robbing KAN and the rinshan tile
    - Apply KAN action
    - Disable Ippatsu
    """
    # A kan made before discarding turns over the previous open or added kan's indicator
    # before its own rinshan draw. An added kan can be robbed first, and that ron is
    # scored, and seen, with the indicator still face down (tenhou: "明槓/加槓は後めくり
    # （打牌または続く嶺上の直前）"); ``_draw_rinshan`` turns it over if nobody robs.
    face_down = state.round_state
    state = _reveal_pending_kan_dora(state, game_config)
    c_p = state.current_player
    config = _resolve_game_config(game_config)
    self_kan_tile_type = action - Tile.NUM_TILE_TYPE_WITH_RED
    # An added kan of a five puts the red copy in the meld once the black ones are
    # gone, and a chankan must score and report that red identity.
    self_kan_tile = jnp.where(
        Hand.has_red_of(state.players.hand_with_red[c_p], self_kan_tile_type)
        & (state.players.hand_with_red[c_p, self_kan_tile_type] == 0),
        Tile.to_red(self_kan_tile_type),
        self_kan_tile_type,
    )
    tile = jnp.where(
        action == Action.OPEN_KAN,
        state.round_state.target,
        self_kan_tile,
    )
    rinshan_tile = state.round_state.deck[_rinshan_ix(state, _replacements_drawn(state))]
    # Apply KAN action to hand, meld, river
    is_open_kan = action == Action.OPEN_KAN
    pon = state.players.pon[(c_p, Tile.to_tile_type(tile))]
    # A self kan of a type the player has ponned can only add to that pon.
    is_added_kan = pon != 0
    open_kan_state = _open_kan(state, game_config)
    selfkan_state = _selfkan(state, action, is_added_kan)
    state = jax.lax.cond(
        is_open_kan,
        lambda: open_kan_state,
        lambda: selfkan_state,
    )
    # 暗槓のみ実際の卓と同様に槓ドラが即開示される。嶺上牌はまだ引かない（``_draw_rinshan``）。
    is_closed_kan = (~is_open_kan) & (~is_added_kan)
    haitei_step = 1 if _kan_moves_haitei(state.constants) else 0  # 0: no dead wall (the transparent table)
    state = jax.lax.cond(
        is_closed_kan,
        lambda s: _replace_state(
            _turn_over_kan_dora(s, game_config), last_deck_ix=s.round_state.last_deck_ix + haitei_step
        ),
        lambda s: s,
        state,
    )
    # The replacement tile is drawn after an open or added kan's indicator turns over when the kan
    # stands (``kan_dora_at_once``, see ``_draw_rinshan``), so its tsumo counts that indicator.
    lookahead_state = state
    if config.kan_dora_at_once:
        lookahead_state = jax.lax.cond(
            is_closed_kan, lambda s: s, lambda s: _turn_over_kan_dora(s, game_config), state
        )
    has_yaku, fan, fu = _yaku_lookahead(
        lookahead_state,
        tile,
        rinshan_tile,
        face_down.dora_indicators,
        face_down.ura_dora_indicators,
        use_red_fives=config.use_red_fives,
        double_wind_pair_fu=config.double_wind_pair_fu,
    )  # The CURRENT_TILE column only matters for a robbed added kan
    state = _replace_state(state,
        has_yaku=has_yaku,
        fan=fan,
        fu=fu,
    )
    # Check if the player can win by RON
    legal_action_mask_4p = state.players.legal_action_mask.at[:, Action.RON].set(
        state.players.can_win[:, Tile.to_tile_type(tile)] & ~_is_furiten(state)
    )
    legal_action_mask_4p = legal_action_mask_4p.at[c_p, Action.RON].set(
        FALSE
    )  # Disable the legal action for the player who declared the KAN
    state = _replace_state(state, legal_action_mask=legal_action_mask_4p)
    # Triple ron is settled inside ``_ron`` itself; only added-kan opens up the
    # robbing-kan window (closed/open kan are not ronnable in default rules).
    next_ron_player, can_any_ron = _next_ron_player(legal_action_mask_4p, c_p)
    chankan_mask = state.constants.ZERO_MASK_2D.at[:, Action.RON].set(legal_action_mask_4p[:, Action.RON])
    return jax.lax.cond(
        is_added_kan & can_any_ron,
        lambda: _replace_state(state,   # type:ignore
            target=jnp.int8(tile),
            last_player=c_p,
            current_player=jnp.int8(next_ron_player),
            legal_action_mask=chankan_mask.at[next_ron_player, Action.PASS].set(TRUE),
            kan_declared=TRUE,  # KAN is declared
            draw_next=FALSE,
            dora_indicators=face_down.dora_indicators,
            ura_dora_indicators=face_down.ura_dora_indicators,
            n_kan_doras=face_down.n_kan_doras,
        ),
        lambda: _replace_state(state,   # type:ignore
            target=jnp.int8(-1),
            # Same as the branch above, so that whether anyone could rob the kan
            # does not show in ``last_player``.
            last_player=jnp.where(is_added_kan, c_p, state.round_state.last_player),
            legal_action_mask=state.constants.ZERO_MASK_2D,
            kan_declared=TRUE,  # KAN is declared
            draw_next=FALSE,
        ),
    )


def _selfkan(state: State, action, is_added_kan):
    """
    Apply SelfKan
    - Branch between ADDED_KAN and CLOSED_KAN
    - Draw the rinshan tile
    - Set the legal action after drawing the rinshan tile
    """
    target = action - Tile.NUM_TILE_TYPE_WITH_RED  # Convert to 0-33
    added_kan_state = _added_kan(state, target)
    closed_kan_state = _closed_kan(state, target)
    return jax.lax.cond(
        is_added_kan,
        lambda: added_kan_state,
        lambda: closed_kan_state,
    )


def _closed_kan(state: State, target):
    """
    Apply CLOSED_KAN
    - Generate a meld from the target
    - Update the hand and meld
    """
    c_p = state.current_player
    if glass.has_glass(state.constants):
        slot = state.players.meld_counts[c_p]
        bits, leaves = glass.meld_from_self_kan(state, c_p, target)
    meld = Meld.init(target + Tile.NUM_TILE_TYPE_WITH_RED, target, src=0)
    state = _append_meld(state, meld, c_p)
    state = _set_player_hand(state, c_p, Hand.closed_kan(state.players.hand_with_red[c_p], target))
    if glass.has_glass(state.constants):
        state = glass.apply_meld(state, c_p, slot, bits, leaves)
    return state


def _added_kan(state: State, target):
    """
    Apply ADDED_KAN
    - Generate a meld from the target
    - Update the hand and meld
    """
    c_p = state.current_player
    pon = state.players.pon[(c_p, target)]
    pon_src = pon >> 2
    pon_idx = pon & 0b11
    melds = state.players.melds.at[(c_p, pon_idx)].set(
        Meld.init(target + Tile.NUM_TILE_TYPE_WITH_RED, target, pon_src)
    )
    hand_with_red_row = Hand.added_kan(state.players.hand_with_red[c_p], target)
    if glass.has_glass(state.constants):
        bits, leaves = glass.meld_from_self_kan(state, c_p, target)
    pon = state.players.pon.at[(c_p, target)].set(jnp.int8(0))
    state = _set_player_hand(_replace_state(state, melds=melds, pon=pon), c_p, hand_with_red_row)
    if glass.has_glass(state.constants):
        state = glass.apply_meld(state, c_p, pon_idx, bits, leaves, add=True)  # the pon's slot
    return state


def _clear_furiten_by_pass(state: State, c_p: Array) -> State:
    """Furiten by pass lasts only until the player's own turn comes round again, by a
    draw or by a pon / chi / open kan. Riichi keeps the player furiten.
    """
    return _replace_state(
        state,
        furiten_by_pass=state.players.furiten_by_pass.at[c_p].set(
            state.players.furiten_by_pass[c_p] & state.players.riichi[c_p]
        ),
    )


def _open_kan(state: State, game_config: Optional[GameConfig] = None):
    """
    Apply OPEN_KAN
    - Generate a meld from the target
    - Update the hand and meld
    """
    c_p = state.current_player
    l_p = state.round_state.last_player
    if glass.has_glass(state.constants):
        slot = state.players.meld_counts[c_p]
        bits, leaves = glass.meld_from_call(state, c_p, l_p, state.round_state.target, jnp.int32(Action.OPEN_KAN), FALSE)
    state = _accept_riichi(state, game_config)
    state = _clear_furiten_by_pass(state, c_p)
    src = _seats_after(l_p, c_p, state.constants.NUM_PLAYERS)
    meld = Meld.init(Action.OPEN_KAN, state.round_state.target, src)
    state = _append_meld(state, meld, c_p)
    hand_with_red_row = Hand.open_kan(state.players.hand_with_red[c_p], state.round_state.target)
    is_hand_concealed = state.players.is_hand_concealed.at[c_p].set(FALSE)
    # Add the meld to the river
    river = River.add_meld(
        state.players.river, Action.OPEN_KAN, l_p, state.players.discard_counts[l_p] - 1, src
    )
    state = _replace_state(state,   # type:ignore
        target=jnp.int8(-1),
        is_hand_concealed=is_hand_concealed,
        river=river,
        has_nagashi_mangan=state.players.has_nagashi_mangan.at[l_p].set(FALSE),
    )
    state = _set_player_hand(state, c_p, hand_with_red_row)
    if glass.has_glass(state.constants):
        state = glass.apply_meld(state, c_p, slot, bits, leaves)
    return state


def _pon(state: State, action: Array, game_config: Optional[GameConfig] = None, *, opaque_first: Array = FALSE):
    """
    Apply PON
    - Generate a meld from the target
    - Update the hand and meld
    - With glass tiles, the kinds that leave the hand (``opaque_first``; ``mahjax.common.glass``)
    """
    c_p = state.current_player
    l_p = state.round_state.last_player
    tar = state.round_state.target
    if glass.has_glass(state.constants):
        slot = state.players.meld_counts[c_p]
        bits, leaves = glass.meld_from_call(state, c_p, l_p, tar, action, opaque_first)
    state = _accept_riichi(state, game_config)
    state = _clear_furiten_by_pass(state, c_p)
    src = _seats_after(l_p, c_p, state.constants.NUM_PLAYERS)
    meld = Meld.init(action, tar, src)
    state = _append_meld(state, meld, c_p)
    pon_hand = Hand.pon(state.players.hand_with_red[c_p], tar, action)
    hand_with_red = state.players.hand_with_red.at[c_p].set(pon_hand)
    is_hand_concealed = state.players.is_hand_concealed.at[c_p].set(FALSE)
    tar_type = Tile.to_tile_type(tar)
    pon = state.players.pon.at[(c_p, tar_type)].set(jnp.int8(src << 2 | state.players.meld_counts[c_p] - 1))
    river = River.add_meld(state.players.river, action, l_p, state.players.discard_counts[l_p] - 1, src)
    # Kuikae is by tile type, so a pon of a five also forbids the other color of five.
    legal_action_mask_4p = (
        state.constants.ZERO_MASK_2D.at[c_p, : Tile.NUM_TILE_TYPE_WITH_RED]
        .set(_set_tile_type_action((hand_with_red[c_p] > 0).astype(jnp.bool_), tar, FALSE))
        .at[c_p, Action.PASS]
        .set(FALSE)
    )
    state = _replace_state(state,   # type:ignore
        target=jnp.int8(-1),
        is_hand_concealed=is_hand_concealed,
        pon=pon,
        legal_action_mask=legal_action_mask_4p,
        river=river,
        has_nagashi_mangan=state.players.has_nagashi_mangan.at[l_p].set(FALSE),
        ippatsu=jnp.zeros_like(state.players.ippatsu),  # A call ends every ippatsu
        draw_next=FALSE,
    )
    state = _set_player_hand(state, c_p, pon_hand)
    if glass.has_glass(state.constants):
        state = glass.apply_meld(state, c_p, slot, bits, leaves)
    return state


def _chi(state: State, action: Array, game_config: Optional[GameConfig] = None, *, opaque_first: Array = FALSE):
    """
    Apply CHI
    - Generate a meld from the target
    - Update the hand and meld
    - With glass tiles, the kinds that leave the hand (``opaque_first``; ``mahjax.common.glass``)
    """
    c_p = state.current_player
    tar_p = state.round_state.last_player  # Absolute position
    tar = state.round_state.target
    if glass.has_glass(state.constants):
        slot = state.players.meld_counts[c_p]
        bits, leaves = glass.meld_from_call(state, c_p, tar_p, tar, action, opaque_first)
    state = _accept_riichi(state, game_config)
    state = _clear_furiten_by_pass(state, c_p)
    meld = Meld.init(action, tar, src=jnp.int32(state.constants.NUM_PLAYERS - 1))  # from the left
    state = _append_meld(state, meld, c_p)
    chi_hand = Hand.chi(state.players.hand_with_red[c_p], tar, action)
    hand_with_red = state.players.hand_with_red.at[c_p].set(chi_hand)
    is_hand_concealed = state.players.is_hand_concealed.at[c_p].set(FALSE)
    legal_action_mask_4p = (
        _mask_after_chi(state, hand_with_red, c_p, tar, action, game_config)
        .at[c_p, Action.PASS]
        .set(FALSE)
    )
    # Add the meld to the river
    river = River.add_meld(
        state.players.river, action, tar_p, state.players.discard_counts[tar_p] - 1, jnp.int32(state.constants.NUM_PLAYERS - 1)
    )
    state = _replace_state(state,   # type:ignore
        target=jnp.int8(-1),
        is_hand_concealed=is_hand_concealed,
        legal_action_mask=legal_action_mask_4p,
        river=river,
        has_nagashi_mangan=state.players.has_nagashi_mangan.at[tar_p].set(FALSE),
        ippatsu=jnp.zeros_like(state.players.ippatsu),  # A call ends every ippatsu
        draw_next=FALSE,
    )
    state = _set_player_hand(state, c_p, chi_hand)
    if glass.has_glass(state.constants):
        state = glass.apply_meld(state, c_p, slot, bits, leaves)
    return state


def _mask_after_chi(
    state: State, hand: Array, c_p: Array, target: Array, action: Array, game_config: Optional[GameConfig] = None
) -> Array:
    """
    Generate legal action after CHI
    - Prohibit eating changes (喰いかえ)
    - If the prohibited tile is 5, also prohibit red tiles
    """
    tile_mask = _discard_tile_mask_after_chi(
        hand[c_p], target, action, _resolve_game_config(game_config).allow_suji_kuikae
    )
    player_mask = state.constants.ZERO_MASK_1D.at[: Tile.NUM_TILE_TYPE_WITH_RED].set(tile_mask)
    # Build the legal action mask for the player
    legal_action_mask_4p = state.constants.ZERO_MASK_2D.at[c_p].set(player_mask)
    return legal_action_mask_4p


def _pass(state: State, game_config: Optional[GameConfig] = None):
    """
    Apply PASS
    - For discarded tile
    - If the player who can RON, KAN, PON, CHI passes, set the next player from the legal action
    - If no next meld player, proceed to the next player's draw
    """
    config = _resolve_game_config(game_config)
    c_p = state.current_player
    # Passing on a robbable kan, or on a kita's north, gives the turn back to its player.
    can_robbing_kan = state.round_state.kan_declared
    if state.constants.HAS_KITA:
        can_robbing_kan = can_robbing_kan | state.round_state.kita_declared
    is_ron_player = jnp.bool_(state.players.legal_action_mask[c_p, Action.RON])
    # Letting a RON go makes the player furiten until their next turn, whatever follows.
    state = _replace_state(
        state,
        furiten_by_pass=state.players.furiten_by_pass.at[c_p].set(
            state.players.furiten_by_pass[c_p] | is_ron_player
        ),
    )
    # Only what was offered is declined; a call still waiting on a higher claim stays.
    legal_action_mask_4p = state.players.legal_action_mask.at[c_p, :].set(
        state.players.legal_action_mask[c_p] & ~_claims_open_to(state.players.legal_action_mask, c_p)
    )
    post_ron_mask = state.constants.ZERO_MASK_2D.at[:, Action.RON].set(legal_action_mask_4p[:, Action.RON])
    next_ron_player, can_any_ron = _next_ron_player(
        post_ron_mask, state.round_state.last_player
    )
    is_post_ron = state.pending_winners.any()
    # Set the next player from the legal action
    next_meld_player, can_any = _next_meld_player(
        legal_action_mask_4p, state.round_state.last_player
    )  # Reference the current wind for the next meld player
    no_meld_player = jnp.logical_not(can_any)
    # Check if the game is ended (abortive_draw_normal (流局))
    is_abortive_draw_normal = _live_wall_is_empty(state)
    post_ron_state = jax.lax.cond(
        config.allow_double_ron & can_any_ron,
        lambda: _replace_state(
            state,
            current_player=jnp.int8(next_ron_player),
            # Keep every row as a PASS before any RON leaves it, lower calls included:
            # a stored row must not show whether an earlier candidate declared RON.
            legal_action_mask=legal_action_mask_4p.at[next_ron_player, Action.PASS].set(TRUE),
            draw_next=FALSE,
        ),
        lambda: _settle_ron(state),
    )
    passed = jax.lax.cond(
        is_post_ron,
        lambda: post_ron_state,
        lambda: jax.lax.cond(
            no_meld_player,
            lambda: _replace_state(state,   # type:ignore
                current_player=jnp.where(
                    can_robbing_kan,
                    jnp.int8(state.round_state.last_player),
                    jnp.int8(_next_seat(state.round_state.last_player, state.constants.NUM_PLAYERS)),
                ),
                target=jnp.int8(-1),
                draw_next=TRUE & ~can_robbing_kan,
                is_abortive_draw_normal=is_abortive_draw_normal,
                legal_action_mask=legal_action_mask_4p,
            ),
            lambda: _replace_state(state,   # type:ignore
                current_player=jnp.int8(next_meld_player),
                target=jnp.int8(state.round_state.target),
                legal_action_mask=legal_action_mask_4p.at[
                    next_meld_player, Action.PASS
                ].set(TRUE),
            ),
        ),
    )
    # Nobody took the discard after the fourth kan: the four-kan abortive draw. Four kans by
    # two or more players can only mean that discard, since it ends the round either way.
    is_four_kan_draw = config.enable_special_abortive_draw & ~can_robbing_kan & _is_four_kan_draw(state)
    return jax.lax.cond(
        is_four_kan_draw & ~is_post_ron & no_meld_player,
        # A riichi declared on that discard stands, and its stick stays on the table.
        lambda: _trigger_special_abortive_draw(_accept_riichi(passed, game_config)),
        lambda: passed,
    )


def _riichi(state: State):
    """
    Apply RIICHI
    - Set the RIICHI declared flag
    - Generate the legal action for the player after RIICHI
    """
    c_p = state.current_player
    legal_action_mask_for_discard = Hand.riichi_discard_mask(state.players.hand_with_red[c_p])
    player_mask = state.constants.ZERO_MASK_1D.at[: Tile.NUM_TILE_TYPE_WITH_RED].set(legal_action_mask_for_discard)
    player_mask = player_mask.at[state.round_state.last_draw].set(
        (state.players.hand_with_red[c_p, state.round_state.last_draw] >= 2)
        & legal_action_mask_for_discard[state.round_state.last_draw]
    )
    player_mask = player_mask.at[Action.TSUMOGIRI].set(legal_action_mask_for_discard[state.round_state.last_draw])
    return _replace_state(state,   # type:ignore
        legal_action_mask=state.players.legal_action_mask.at[c_p].set(player_mask),
        riichi_declared=state.players.riichi_declared.at[c_p].set(TRUE),
        draw_next=FALSE,
    )


def _ron(state: State, game_config: Optional[GameConfig] = None) -> State:
    """
    Apply RON
    - Calculate the score of the winner (consider only the remainder when divided by 100)
    - Hold it back until everyone who can ron the tile has answered (``_settle_ron``)
    """
    c_p = state.current_player
    config = _resolve_game_config(game_config)
    is_ippatsu = state.players.ippatsu[c_p] & state.players.riichi[c_p]  # Ippatsu (一発)
    is_double_riichi = state.players.double_riichi[c_p]  # Double Riichi (ダブル立直)
    can_robbing_kan = state.round_state.kan_declared  # RobbingKan (槍槓)
    is_houtei = state.round_state.is_haitei & ~can_robbing_kan  # 河底撈魚
    is_yakuman = state.players.fu[c_p, CURRENT_TILE] == 0  # When Yakuman, fu is 0
    basic_score = Yaku.score(
        state.players.fan[c_p, CURRENT_TILE]
        + (
            jnp.int32(is_ippatsu)
            + jnp.int32(is_double_riichi)
            + jnp.int32(can_robbing_kan)
            + jnp.int32(is_houtei)
        )
        * (
            1 - is_yakuman
        ),  # When Yakuman, do not add ippatsu, double riichi, robbing_kan, houtei
        state.players.fu[c_p, CURRENT_TILE],
        kazoe_yakuman=config.enable_kazoe_yakuman,
        kiriage_mangan=config.enable_kiriage_mangan,
    )
    score = _win_score(basic_score, state.round_state.dealer == c_p)
    # In double-ron, honba and kyotaku are paid only once on the first ron.
    is_first_ron = ~state.pending_winners.any()
    honba = jnp.where(is_first_ron, state.round_state.honba * state.constants.HONBA_SCORE, 0)
    normal_reward = jnp.zeros(state.constants.NUM_PLAYERS, dtype=jnp.float32)
    normal_reward = normal_reward.at[c_p].set(score + honba)
    normal_reward = normal_reward.at[state.round_state.last_player].set(-score - honba)
    if config.pao_own_yakuman_only:
        is_pao, pao_reward = _liable_ron_payments(
            state, c_p, state.players.fan[c_p, CURRENT_TILE], state.round_state.dealer == c_p, honba, config
        )
        is_pao = is_pao & is_yakuman
    else:
        is_pao, pao_player = _pao(state, c_p, config)
        pao_reward = jnp.zeros(state.constants.NUM_PLAYERS, dtype=jnp.float32)
        pao_reward = pao_reward.at[c_p].set(score + honba)
        # The points are split with the discarder, but the honba is the liable player's alone; without
        # ``pao_liable_pays_honba``, the discarder's but in a double yakuman.
        honba_payer = pao_player
        if not config.pao_liable_pays_honba:
            honba_payer = jnp.where(
                state.players.fan[c_p, CURRENT_TILE] >= 2, pao_player, state.round_state.last_player
            )
        pao_reward = pao_reward.at[pao_player].add(-score / 2)
        pao_reward = pao_reward.at[state.round_state.last_player].add(-score / 2)
        pao_reward = pao_reward.at[honba_payer].add(-honba)
    reward = jnp.where(config.enable_pao & is_pao, pao_reward, normal_reward)
    # The Kyotaku is already paid when the RIICHI is declared, so we only need to add the Kyotaku to the winner
    kyotaku_bonus = (
        state.constants.RIICHI_BET_SCORE * state.round_state.kyotaku.astype(jnp.int32) * is_first_ron
    )  # int8 wraps at 13 sticks
    reward = reward.at[c_p].add(kyotaku_bonus)
    # Nothing is paid, recorded or cleared off the table until everyone who can
    # ron this tile has answered: the ones still to answer must not learn how the
    # ones before them did. ``_settle_ron`` pays the whole chain at once.
    pending = jnp.where(is_first_ron, jnp.zeros_like(state.rewards), state.pending_rewards) + reward
    pending_winners = state.pending_winners.at[c_p].set(TRUE)
    remaining_ron_mask = state.constants.ZERO_MASK_2D.at[:, Action.RON].set(
        state.players.legal_action_mask[:, Action.RON]
    )
    remaining_ron_mask = remaining_ron_mask.at[c_p, Action.RON].set(FALSE)
    next_ron_player, can_any_ron = _next_ron_player(
        remaining_ron_mask, state.round_state.last_player
    )
    # The rows a RON leaves are the rows a PASS leaves (see ``_pass``): only what was
    # offered is answered. Calls left there never run, as the window has a winner.
    answered_mask = state.players.legal_action_mask.at[c_p, :].set(
        state.players.legal_action_mask[c_p] & ~_claims_open_to(state.players.legal_action_mask, c_p)
    )
    # 三家和: this is the 3rd RON declared on the same discard. Nobody wins, and as
    # nothing has been paid yet the round is abandoned as it stands; the window is
    # closed, so the three RONs go into the history.
    is_triple_ron = config.enable_special_abortive_draw & (pending_winners.sum() >= 3)
    triple_ron_state = _trigger_special_abortive_draw(
        _replace_state(
            _record_rons(state, pending_winners),
            pending_rewards=jnp.zeros_like(state.rewards),
            pending_winners=jnp.zeros_like(pending_winners),
        )
    )
    # ``continue_ron`` covers both 2nd-RON (double) and 3rd-RON (triple) cases:
    # we hand the turn to the next eligible RON candidate so they can choose
    # RON / PASS. ``allow_double_ron`` config flag gates the whole multi-RON
    # behaviour (legacy name).
    continue_ron = config.allow_double_ron & can_any_ron
    continue_state = _replace_state(
        state,
        current_player=jnp.int8(next_ron_player),
        pending_rewards=jnp.float32(pending),
        pending_winners=pending_winners,
        legal_action_mask=answered_mask.at[next_ron_player, Action.PASS].set(TRUE),
        draw_next=FALSE,
    )
    final_state = _settle_ron(
        _replace_state(state, pending_rewards=jnp.float32(pending), pending_winners=pending_winners)
    )
    return jax.lax.cond(
        is_triple_ron,
        lambda: triple_ron_state,
        lambda: jax.lax.cond(
            continue_ron,
            lambda: continue_state,
            lambda: final_state,
        ),
    )


def _settle_ron(state: State) -> State:
    """
    Close a ron window once its last player has answered, RON or PASS
    - Pay every ron declared on the tile at once, and record them
    - Leave the turn with the last winner, so the closed round does not show whether anyone declined
    """
    winners = state.pending_winners
    # The winner ``_next_ron_player`` asked last, i.e. the farthest from the discarder.
    num_players = state.constants.NUM_PLAYERS
    distance = _seats_after(jnp.arange(num_players), state.round_state.last_player, num_players)
    last_winner = jnp.argmax(jnp.where(winners, distance, -1))
    return _replace_state(
        _record_rons(state, winners),
        current_player=jnp.int8(last_winner),
        terminated_round=TRUE,
        score=jnp.int32(state.round_state.score + state.pending_rewards),
        rewards=jnp.float32(state.pending_rewards),
        pending_rewards=jnp.zeros_like(state.rewards),
        pending_winners=jnp.zeros_like(winners),
        kyotaku=jnp.int8(0),
        has_won=state.players.has_won | winners,
        legal_action_mask=state.constants.ZERO_MASK_2D.at[:, Action.DUMMY].set(TRUE),
        kan_declared=FALSE,
        draw_next=FALSE,
        **({"kita_declared": FALSE} if state.constants.HAS_KITA else {}),  # a ronned north draws no replacement
    )


def _record_rons(state: State, winners: Array) -> State:
    """Record a RON for each of ``winners``, in the order ``_next_ron_player`` asked them."""
    num_players = state.constants.NUM_PLAYERS
    for distance in range(num_players):
        seat = (state.round_state.last_player + distance) % num_players
        state = _write_action_history(state, seat, jnp.int32(Action.RON), winners[seat])
    return state


def _tsumo(state: State, game_config: Optional[GameConfig] = None) -> State:
    """
    Apply TSUUMO
    - Calculate the score of the winner
    - Update the score
    - terminated=true
    - Clear the Kyotaku
    - Check if the game is ended (abortive_draw_normal (流局))
    """
    c_p = state.current_player
    config = _resolve_game_config(game_config)
    _dealer = state.round_state.dealer
    can_after_kan = (
        state.round_state.can_after_kan
    )  # Check if the game is ended (AfterKan (嶺上開花))
    is_ippatsu = state.players.ippatsu[c_p] & state.players.riichi[c_p]  # Ippatsu (一発)
    is_double_riichi = state.players.double_riichi[c_p]  # Double Riichi (ダブル立直)
    is_haitei = state.round_state.is_haitei & ~can_after_kan  # 海底摸月 (last live-wall tsumo)
    # Check for Blessing of the Heaven/Earth (天和/地和)
    is_pure_first_turn = _is_uninterrupted_first_turn(state, state.round_state.next_deck_ix)
    is_hand_yakuman = state.players.fu[c_p, CURRENT_TILE] == 0
    is_yakuman = is_hand_yakuman | is_pure_first_turn
    fan = state.players.fan[c_p, CURRENT_TILE]
    fan = jnp.where(
        is_hand_yakuman,
        fan + is_pure_first_turn,
        jnp.where(
            is_pure_first_turn,  # Blessing of the Heaven(天和) and Earth(地和)
            1,
            fan,
        ),
    )
    fan = jnp.where(
        is_yakuman,
        fan,
        fan
        + (
            jnp.int8(can_after_kan)
            + jnp.int8(is_ippatsu)
            + jnp.int8(is_double_riichi)
            + jnp.int8(is_haitei)
        ),
    )  # When Yakuman, do not add AfterKan, Ippatsu, Double Riichi, Bottom of the Sea (海底摸月)
    fu = jnp.where(is_yakuman, 0, state.players.fu[c_p, CURRENT_TILE])
    basic_score = Yaku.score(
        jnp.int32(fan),  # Calculate the score when the tile is discarded
        jnp.int32(fu),
        kazoe_yakuman=config.enable_kazoe_yakuman,
        kiriage_mangan=config.enable_kiriage_mangan,
    )
    num_players = state.constants.NUM_PLAYERS
    honba = state.round_state.honba * state.constants.HONBA_PER_PAYER
    normal_reward = _tsumo_payments(c_p, _dealer, basic_score, honba, num_players)
    if config.pao_own_yakuman_only:
        is_pao, pao_reward = _liable_tsumo_payments(state, c_p, fan, config)
        is_pao = is_pao & is_hand_yakuman
    else:
        is_pao, pao_player = _pao(state, c_p, config)
        # The liable player pays all the tsumo collects, honba included.
        pao_reward = jnp.zeros(num_players, dtype=jnp.float32)
        pao_reward = pao_reward.at[c_p].set(normal_reward[c_p])
        pao_reward = pao_reward.at[pao_player].set(-normal_reward[c_p])
        if not config.pao_liable_pays_honba:
            # Without ``pao_liable_pays_honba``: each of the three pays their own of a double yakuman.
            own_honba = jnp.where(jnp.arange(num_players) == c_p, 0, honba).astype(jnp.float32)
            pao_reward = jnp.where(fan >= 2, pao_reward.at[pao_player].add(own_honba.sum()) - own_honba, pao_reward)
    reward = jnp.where(config.enable_pao & is_pao, pao_reward, normal_reward)
    # The Kyotaku is already paid when the RIICHI is declared, so we only need to add the Kyotaku to the winner
    kyotaku_bonus = state.constants.RIICHI_BET_SCORE * state.round_state.kyotaku.astype(jnp.int32)  # int8 wraps at 13 sticks
    reward = reward.at[c_p].add(kyotaku_bonus)
    score = state.round_state.score + reward
    return _replace_state(state,   # type:ignore
        terminated_round=TRUE,
        rewards=jnp.float32(reward),
        score=jnp.int32(score),
        kyotaku=jnp.int8(0),  # Clear the Kyotaku
        has_won=state.players.has_won.at[c_p].set(TRUE),
        legal_action_mask=state.constants.ZERO_MASK_2D.at[:, Action.DUMMY].set(
            TRUE
        ),  # Set the dummy action
    )


def _abortive_draw_normal(state: State, game_config: Optional[GameConfig] = None) -> State:
    """
    Apply ABORTIVE_DRAW_NORMAL
    - Calculate the score of the winner
    - Update the score
    - terminated=true
    - Clear the Kyotaku
    - Check if the game is ended (abortive_draw_normal (流局))
    """
    # Normal Draw (流局): a nagashi mangan replaces the noten payments, on a table that has it.
    tenpai = _tenpai(state, game_config)
    rewards = _noten_payments(state, tenpai)
    if _resolve_game_config(game_config).enable_nagashi_mangan:
        rewards = jnp.where(
            state.players.has_nagashi_mangan.any(),
            _nagashi_mangan_payments(state).astype(jnp.int32),
            rewards,
        )
    return _replace_state(state,   # type:ignore
        rewards=rewards.astype(jnp.float32),
        score=jnp.int32(state.round_state.score + jnp.float32(rewards)),  # Update the score
        legal_action_mask=state.constants.ZERO_MASK_2D.at[:, Action.DUMMY].set(
            TRUE
        ),  # Set the dummy action
        terminated_round=TRUE,
        draw_next=FALSE,
    )


def _tenpai(state: State, game_config: Optional[GameConfig] = None) -> Array:
    """Whether each player is tenpai at an exhaustive draw: waits on a tile (``can_win``), with
    ``tenpai_counts_melded_copies`` on one they do not hold all four of with their melds."""
    can_win = state.players.can_win
    if _resolve_game_config(game_config).tenpai_counts_melded_copies:
        melded = jax.vmap(jax.vmap(Meld.tile_counts))(state.players.melds).sum(axis=1)
        can_win = can_win & (state.players.hand + melded < 4)
    return can_win.any(axis=-1)


def _noten_payments(state: State, tenpai: Array) -> Array:
    """Each player's noten payment in an exhaustive draw, shaped (NUM_PLAYERS,): the noten
    players pay ``NOTEN_PENALTY_SCORE`` between them to the tenpai players. Nothing moves
    when everyone or nobody is tenpai."""
    num_players = state.constants.NUM_PLAYERS
    pool = state.constants.NOTEN_PENALTY_SCORE
    n_tenpai = tenpai.sum()
    n_not_tenpai = num_players - n_tenpai
    payments = jnp.where(tenpai, pool // n_tenpai, -pool // n_not_tenpai)
    return jnp.where(
        jnp.logical_or(n_tenpai == 0, n_tenpai == num_players),
        jnp.zeros(num_players, dtype=jnp.int32),
        payments,
    )


def _nagashi_mangan_payments(state: State) -> Array:
    """Every nagashi mangan (流し満貫) is paid as a mangan tsumo without honba; the
    payments are summed per player."""
    return (
        jax.vmap(_mangan_tsumo, in_axes=(None, 0, None, None))(
            state,
            jnp.arange(state.constants.NUM_PLAYERS, dtype=jnp.int32),
            state.round_state.dealer,
            jnp.int8(0),
        )
        * state.players.has_nagashi_mangan[:, None]
    ).sum(axis=0)


def _special_next_round(
    state: State,
    key: PRNGKey,
    game_config: Optional[GameConfig] = None,
    *,
    prepared_next_round: Optional[Tuple[Array, ...]] = None,
) -> State:
    """After a special abortive draw the dealer deals again, with one more honba."""
    if prepared_next_round is None:
        prepared_next_round = _prepare_next_round_assets(state, key, game_config)
    return _init_for_next_round_from_prepared(
        _carry_over(state, will_dealer_continue=TRUE), prepared_next_round, game_config
    )


def _pao_liable(state: State, winner: Array, game_config: Optional[GameConfig] = None) -> Array:
    """Who is liable (パオ) for each pao yakuman of ``winner``'s hand, shaped (3,): big three dragons,
    big four winds and four kans; -1 where nobody is.

    For the dragons or the winds it is the player whose discard was called for the last of their
    sets. A closed kan counts among the sets shown, but when it
    is the last of them its tile was drawn, and nobody is liable. For four kans, with
    ``pao_four_kans``, it is the player whose discard made the fourth kan, an open kan
    (``_four_kans_liable``).
    """
    melds = state.players.melds[winner]
    valid = jnp.arange(melds.shape[0]) < state.players.meld_counts[winner]
    targets = jax.vmap(Meld.target)(melds)
    actions = jax.vmap(Meld.action)(melds)
    srcs = jax.vmap(Meld.src)(melds)
    # An added kan keeps the pon's slot and ``src`` (see ``_added_kan``), so it still
    # counts as the set that was called.
    is_called = valid & (
        (actions == Action.PON)
        | (actions == Action.PON_RED)
        | (actions == Action.OPEN_KAN)
        | (Action.is_selfkan(actions) & (srcs != 0))
    )
    is_shown = is_called | (valid & Action.is_selfkan(actions))  # and the closed kans
    slots = jnp.arange(melds.shape[0], dtype=jnp.int32)

    def _liable_for(first: int, last: int) -> Array:
        """The liable player when every tile type from ``first`` to ``last`` is a set shown, the last called."""
        complete = jnp.all(
            jnp.stack([jnp.any(is_shown & (targets == tile_type)) for tile_type in range(first, last + 1)])
        )
        last_slot = jnp.max(jnp.where(is_shown & (targets >= first) & (targets <= last), slots, -1))
        return jnp.where(
            complete & is_called[last_slot], (winner + srcs[last_slot]) % state.constants.NUM_PLAYERS, -1
        )

    four_kans = jnp.int32(-1)
    if _resolve_game_config(game_config).pao_four_kans:
        four_kans = _four_kans_liable(state, winner)
    return jnp.stack([_liable_for(31, 33), _liable_for(27, 30), four_kans]).astype(jnp.int32)


def _four_kans_liable(state: State, winner: Array) -> Array:
    """The player whose discard made ``winner``'s fourth kan, an open kan, or -1.

    An open or closed kan takes the next meld slot, so the fourth kan is the last slot, unless it was
    added to a pon of an earlier slot. The round's history (``action_history``) tells which kan came
    last: an added kan's tile was drawn, so it makes nobody liable."""
    last_meld = state.players.melds[winner, -1]
    players, actions = state.round_state.action_history[0], state.round_state.action_history[1].astype(jnp.int32)
    is_kan = (players == winner) & ((actions == Action.OPEN_KAN) | Action.is_selfkan(actions))
    last_kan = jnp.max(jnp.where(is_kan, jnp.arange(actions.shape[0]), -1))
    by_open_kan = (
        (state.players.n_kan[winner] == 4)
        & (Meld.action(last_meld) == Action.OPEN_KAN)
        & (last_kan >= 0)
        & (actions[jnp.maximum(last_kan, 0)] == Action.OPEN_KAN)
    )
    return jnp.where(by_open_kan, (winner + Meld.src(last_meld)) % state.constants.NUM_PLAYERS, -1)


def _pao(state: State, winner: Array, game_config: Optional[GameConfig] = None) -> Tuple[Array, Array]:
    """Whether a player is liable for ``winner``'s yakuman (``_pao_liable``), and who: the first of them."""
    liable = _pao_liable(state, winner, game_config)
    is_pao = (liable >= 0).any()
    return is_pao, jnp.where(is_pao, liable[jnp.argmax(liable >= 0)], jnp.int32(0))


def _liable_ron_payments(
    state: State, winner: Array, yakuman: Array, is_dealer: Array, honba: Array, game_config: Optional[GameConfig]
) -> Tuple[Array, Array]:
    """Whether anyone is liable for ``winner``'s ron on a ``yakuman``-fold yakuman, and the payments,
    with ``pao_own_yakuman_only``: each liable player and the discarder pay half of the
    yakuman that player made certain, and the discarder pays the other yakuman. ``honba`` (in score
    units) is the liable player's with ``pao_liable_pays_honba``; otherwise the discarder's, but in
    a double yakuman the liable player's (積み場は放銃者の負担、ダブル役満のロンアガリは責任払い)."""
    discarder = state.round_state.last_player
    liable = _pao_liable(state, winner, game_config)
    is_liable = liable >= 0
    one = _win_score(Yaku.score(jnp.int32(1), jnp.int32(0)), is_dealer)  # a single yakuman
    payments = jnp.zeros(state.constants.NUM_PLAYERS, dtype=jnp.float32)
    payments = payments.at[discarder].add(-one * jnp.maximum(yakuman - is_liable.sum(), 0))
    for k in range(liable.shape[0]):
        half = jnp.where(is_liable[k], one / 2, 0.0)
        payments = payments.at[jnp.maximum(liable[k], 0)].add(-half).at[discarder].add(-half)
    first_liable = jnp.maximum(liable[jnp.argmax(is_liable)], 0)
    if _resolve_game_config(game_config).pao_liable_pays_honba:
        honba_payer = first_liable
    else:
        honba_payer = jnp.where(yakuman >= 2, first_liable, discarder)
    payments = payments.at[honba_payer].add(-honba)
    return is_liable.any(), payments.at[winner].set(-payments.sum())


def _liable_tsumo_payments(
    state: State, winner: Array, yakuman: Array, game_config: Optional[GameConfig]
) -> Tuple[Array, Array]:
    """Whether anyone is liable for ``winner``'s tsumo on a ``yakuman``-fold yakuman, and the
    payments, with ``pao_own_yakuman_only``: each liable player pays the whole of the
    yakuman they made certain, and the other yakuman are a tsumo the three pay. The honba is the
    liable player's; without ``pao_liable_pays_honba``, in a double yakuman a tsumo's honba as usual
    (ダブル役満のツモアガリは全員から)."""
    num_players = state.constants.NUM_PLAYERS
    dealer = state.round_state.dealer
    liable = _pao_liable(state, winner, game_config)
    is_liable = liable >= 0
    one = _win_score(Yaku.score(jnp.int32(1), jnp.int32(0)), winner == dealer)
    rest = jnp.maximum(yakuman - is_liable.sum(), 0)  # fu 0: ``rest`` yakuman, none if 0
    no_honba = jnp.int32(0)  # the honba follow below
    payments = _tsumo_payments(winner, dealer, Yaku.score(rest, jnp.int32(0)), no_honba, num_players).at[winner].set(0)
    for k in range(liable.shape[0]):
        payments = payments.at[jnp.maximum(liable[k], 0)].add(jnp.where(is_liable[k], -one, 0.0))
    honba = state.round_state.honba
    first_liable = jnp.maximum(liable[jnp.argmax(is_liable)], 0)
    honba_payments = jnp.zeros(num_players).at[first_liable].set(honba * state.constants.HONBA_SCORE)
    if not _resolve_game_config(game_config).pao_liable_pays_honba:
        payers = jnp.arange(num_players) != winner
        honba_payments = jnp.where(
            yakuman >= 2, jnp.where(payers, honba * state.constants.HONBA_PER_PAYER, 0), honba_payments
        )
    payments = payments - honba_payments
    return is_liable.any(), payments.at[winner].set(-payments.sum())


def _win_score(basic_score: Array, is_dealer: Array) -> Array:
    """A win's value in score units (100 points), rounded up: six times the basic points
    for the dealer and four times for anyone else."""
    return jnp.ceil(jnp.where(is_dealer, basic_score * 6, basic_score * 4) / 100)


def _tsumo_payments(winner: Array, dealer: Array, basic_score: Array, honba: Array, num_players: int) -> Array:
    """Every player's share of a tsumo, in score units: the dealer pays twice the basic
    points and everyone else once, each rounded up to 100, and each payer adds ``honba``."""
    s1 = jnp.ceil(basic_score / 100)
    s2 = jnp.ceil(basic_score * 2 / 100)
    payers = num_players - 1
    return jnp.where(
        dealer == winner,
        jnp.full(num_players, -s2 - honba, dtype=jnp.float32).at[winner].set(s2 * payers + payers * honba),
        jnp.full(num_players, -s1 - honba, dtype=jnp.float32)
        .at[dealer]
        .set(-s2 - honba)
        .at[winner]
        .set(s1 * (payers - 1) + s2 + payers * honba),
    )


def _mangan_tsumo(state: State, winner: Array, dealer: Array, honba: Array) -> Array:
    return _tsumo_payments(
        winner,
        dealer,
        Yaku.score(jnp.int32(5), jnp.int32(30)),
        honba * state.constants.HONBA_PER_PAYER,
        state.constants.NUM_PLAYERS,
    )


def _rank_order(round_state) -> Array:
    """Players from first place to last: by score, and on equal score by the seat wind they started the game with."""
    return jnp.lexsort((round_state.init_wind, -round_state.score))


def _return_score(state: State, config: GameConfig) -> int:
    """The return points (返し) in score units: the rule's, or the table's."""
    points = config.return_points if config.return_points is not None else state.constants.TARGET_POINTS
    return points // 100


def _final_score(state: State, game_config: Optional[GameConfig] = None) -> Array:
    """Score at game end: raw score plus uma, with the riichi sticks to the top.

    The uma is ``order_points``, or with ``uki_uma`` the row for how many players have the return
    points or more (浮き). With ``split_tied_uma`` tied players share the uma of their places, and
    the sticks left too when they are top. Without ``leftover_sticks_to_top`` the sticks left on the
    table are 供託: nobody gets them.
    """
    config = _resolve_game_config(game_config)
    round_state = state.round_state
    score = round_state.score
    order = _rank_order(round_state)
    if config.uki_uma is None:
        by_place = round_state.order_points
    else:
        floating = (score >= _return_score(state, config)).sum()
        by_place = jnp.asarray(config.uki_uma, dtype=jnp.int32)[floating] // 100
    sticks = state.constants.RIICHI_BET_SCORE * round_state.kyotaku.astype(jnp.int32)
    if config.split_tied_uma:
        rank_points = _shared_by_place(score, by_place, round_state.init_wind)
        if config.leftover_sticks_to_top:
            top_only = jnp.zeros_like(by_place).at[0].set(sticks)
            rank_points = rank_points + _shared_by_place(score, top_only, round_state.init_wind)
        return score + rank_points
    score = score + jnp.zeros_like(score).at[order].set(by_place)
    if config.leftover_sticks_to_top:
        score = score.at[order[0]].add(sticks)
    return score


def _shared_by_place(score: Array, by_place: Array, init_wind: Array) -> Array:
    """``by_place`` (in score units for 1st, 2nd, ...) for each player, tied players sharing what the
    places they hold have: each takes the share rounded down to the score unit, and the one who sat
    nearest the first dealer (``init_wind``) the rest."""
    level = score[None, :] == score[:, None]  # who is level with each player, themselves included
    above = (score[None, :] > score[:, None]).sum(axis=1)  # the players above each player
    n_level = level.sum(axis=1)
    places = jnp.arange(score.shape[0])
    held = (places[None, :] >= above[:, None]) & (places[None, :] < (above + n_level)[:, None])
    total = (held * by_place[None, :]).sum(axis=1).astype(score.dtype)
    share = total // n_level
    nearest = ~(level & (init_wind[None, :] < init_wind[:, None])).any(axis=1)
    return share + jnp.where(nearest, total - share * n_level, 0)


def _is_game_end(state: State, will_dealer_continue: Array, game_config: Optional[GameConfig] = None) -> Array:
    """Whether the hanchan/tonpuusen is over now that a kyoku has ended.

    ``round`` is 0-based and ``round_limit`` is the index of the last regular
    kyoku, so a half game ends after South-4 (``round_limit == 7``). If nobody
    has reached ``TARGET_SCORE`` there, the deal runs on into the extra rounds
    (西入) and ends as soon as someone does, or unconditionally once the last
    extra round has been played. A player below zero ends the game at once.

    The rules may switch these off: without ``enable_extra_rounds`` the game ends when the deal
    leaves the last round (no 西入), without ``bust_ends_game`` a player below zero plays on, and
    without ``enable_agari_yame`` a dealer who is top at the last round keeps the deal like any other.
    """
    config = _resolve_game_config(game_config)
    round_state = state.round_state
    score = round_state.score
    extra_rounds = state.constants.SUDDEN_DEATH_ROUNDS if config.enable_extra_rounds else 0
    is_final_round = round_state.round >= round_state.round_limit
    is_last_extra_round = round_state.round >= round_state.round_limit + extra_rounds
    # The deal leaves the current dealer, or it stays but they are top and stop.
    deal_passes = ~will_dealer_continue
    if config.enable_agari_yame:
        deal_passes = deal_passes | (_rank_order(round_state)[0] == round_state.dealer)
    is_bust = (score < 0).any() if config.bust_ends_game else FALSE
    return (
        is_bust
        # The last extra round still gives way to the dealer's renchan.
        | (is_last_extra_round & ~will_dealer_continue)
        | (is_final_round & deal_passes & (score.max() >= _return_score(state, config)))
    )


def _will_dealer_continue(state: State, game_config: Optional[GameConfig] = None) -> Array:
    """Whether the dealer deals the next round too: they won, or nobody won and they are tenpai."""
    hora = state.players.has_won
    is_tempai = _tenpai(state, game_config)
    dealer = state.round_state.dealer
    has_other_than_dealer_won = hora.any() & ~hora[dealer]
    return jnp.logical_or(is_tempai[dealer] & ~has_other_than_dealer_won, hora[dealer])


def _carry_over(state: State, will_dealer_continue: Array) -> State:
    """The state the next round is dealt into.

    If ``will_dealer_continue``, the dealer and the round stay; otherwise the deal
    passes to the next seat. The honba goes up when nobody won or the dealer
    continues, and resets otherwise. The round limit, the starting winds, the uma,
    the scores and the riichi sticks carry over.
    """
    dealer = state.round_state.dealer
    num_players = state.constants.NUM_PLAYERS
    next_dealer = jnp.where(will_dealer_continue, dealer, _next_seat(dealer, num_players))
    has_winner = state.players.has_won.any()
    return _make_state(
        type(state),
        current_player=next_dealer,  # Start from the dealer
        dealer=next_dealer,
        seat_wind=_calc_wind(next_dealer, num_players),
        round=jnp.where(will_dealer_continue, state.round_state.round, state.round_state.round + 1),
        # _make_state starts from default_state(), so ANY field not passed here
        # silently reverts to the dataclass default -- round_limit would drop to 7
        # regardless of the 4 ('east') or 8 the env configured, so the game would
        # run past its intended end and the observation would report the wrong
        # round_limit from the second kyoku onward.
        round_limit=state.round_state.round_limit,
        init_wind=state.round_state.init_wind,
        order_points=state.round_state.order_points,
        honba=jnp.where(~has_winner | will_dealer_continue, state.round_state.honba + 1, 0),
        kyotaku=state.round_state.kyotaku,
        score=state.round_state.score,
    )


def _next_round(
    state: State,
    key: PRNGKey,
    game_config: Optional[GameConfig] = None,
    *,
    prepared_next_round: Optional[Tuple[Array, ...]] = None,
) -> State:
    """
    Move to the next round (``key`` deals the new wall)
    - Process the next round
    - Move the dealer
    - Process the round
    - If the round is ended, calculate the rank points. The Kyotaku is the top (same point wind order)
    - DUMMY sharing: the turn rotates until every player has confirmed the round's end, then the next round starts
    """
    dc = state.round_state.dummy_count  # int8
    if prepared_next_round is None:
        prepared_next_round = _prepare_next_round_assets(state, key, game_config)

    # ---- During the DUMMY sharing phase, only rotate ----
    def _rotate_once(s: State):
        will_dealer_continue = _will_dealer_continue(s, game_config)
        final_score = _final_score(s, game_config)

        game_end = _is_game_end(s, will_dealer_continue, game_config)
        return _replace_state(s,
            current_player=jnp.int8(_next_seat(s.current_player, s.constants.NUM_PLAYERS)),
            terminated=(s.round_state.dummy_count == 0) & game_end,
            dummy_count=jnp.int8(
                s.round_state.dummy_count + jnp.int8(1)
            ),  # Strictly set the dtype
            score=jnp.where(
                (s.round_state.dummy_count == 0) & game_end, final_score, s.round_state.score
            ),  # Reflect the final score in the first DUMMY sharing phase
            rewards=jnp.where(
                (s.round_state.dummy_count == 0) & game_end,
                jnp.float32(final_score - s.round_state.score),
                s.rewards,
            ),
        )

    # ---- After the DUMMY sharing phase (NUM_PLAYERS - 1 rotations), start the next round or end the game ----
    def _finalize_and_start_next(s: State):
        will_dealer_continue = _will_dealer_continue(s, game_config)
        next_round_state = _init_for_next_round_from_prepared(
            _carry_over(s, will_dealer_continue),
            prepared_next_round,
            game_config,
        )

        terminated_state = _replace_state(
            s,
            score=s.round_state.score,
            terminated=TRUE,
        )

        game_end = _is_game_end(s, will_dealer_continue, game_config)
        # Determine the next round or end the game
        return jax.lax.cond(
            game_end,
            lambda: _replace_state(terminated_state,
                current_player=jnp.int8(terminated_state.round_state.dealer),
                dummy_count=jnp.int8(0),
            ),
            lambda: _replace_state(next_round_state,
                current_player=jnp.int8(next_round_state.round_state.dealer),
                dummy_count=jnp.int8(0),
            ),
        )

    # Branch at the entrance
    final_start_state = _finalize_and_start_next(state)
    rotate_state = _rotate_once(state)
    return jax.lax.cond(
        dc == jnp.int8(state.constants.NUM_PLAYERS - 1),
        lambda: final_start_state,
        lambda: rotate_state,  # Early return here
    )


def _start_next_round_or_end_game(
    state: State,
    key: PRNGKey,
    game_config: Optional[GameConfig] = None,
) -> State:
    """``auto`` round_end round transition (no DUMMY sharing).

    Called when
    ``terminated_round`` becomes True (RON / TSUMO / 流局) and the env is not in
    ``single`` mode. Branches into game-end (terminated=True with final score) or
    next-round init state (rewards from the round-end step are preserved).
    """
    final_score = _final_score(state, game_config)
    will_dealer_continue = _will_dealer_continue(state, game_config)
    game_end = _is_game_end(state, will_dealer_continue, game_config)

    prepared = _prepare_next_round_assets(state, key, game_config)
    next_round_state = _init_for_next_round_from_prepared(
        _carry_over(state, will_dealer_continue), prepared, game_config
    )
    next_round_state = _replace_state(next_round_state,
        current_player=jnp.int8(next_round_state.round_state.dealer),
        rewards=state.rewards,
        step_count=state.step_count,
    )

    terminated_state = _replace_state(state,
        score=jnp.int32(final_score),
        rewards=jnp.float32(state.rewards + (final_score - state.round_state.score)),
        terminated=TRUE,
    )

    return jax.lax.cond(
        game_end,
        lambda: terminated_state,
        lambda: next_round_state,
    )
