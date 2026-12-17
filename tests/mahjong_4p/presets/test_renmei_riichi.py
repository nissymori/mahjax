"""Riichi under the rules of the 日本プロ麻雀連盟 (``RENMEI``).

- Riichi may be declared with no draw of one's own left (ツモ番がなくてもリーチ), but not with the
  last discard of the round, the houtei tile (ホーテイ牌でのリーチはかけられない).
- There is no bust, so a player below 1,000 points may still put up the stick.
- After riichi a closed kan of the drawn tile is made if it leaves the waits as they were. The rule
  book also asks that it keep the sets of the hand (手牌構成); every preset shares the check on
  the waits, which lets a kan through that only takes a reading of the hand away (111222333m).
- Letting a win go after riichi makes the player furiten for the rest of the round (アガリ選択あり、
  以後フリテン); outside riichi a ron let go lasts until the player's next draw (同巡内フリテン).
  Furiten riichi is allowed.
"""

import jax
import jax.numpy as jnp
import pytest

from mahjax.common.action import Action
from mahjax.common.hand import Hand
from mahjax.common.logic import (
    _discard,
    _draw,
    _draw_rinshan,
    _init,
    _mask_after_draw,
    _mask_after_draw_in_riichi,
    _pass,
    _replace_state,
)
from mahjax.common.tile import Tile
from mahjax.mahjong_4p.config import RENMEI
from mahjax.mahjong_4p.state import State, default_state

from .helpers import counts, tile, with_hands

KAN = Tile.NUM_TILE_TYPE_WITH_RED


def _ready(**overrides):
    """The dealer has drawn 123456789m 123p 55p, a hand that can declare riichi; ``overrides`` set
    one precondition around it."""
    state = _init(State, jax.random.PRNGKey(5), RENMEI)
    c_p = int(state.current_player)
    hand = counts("123456789m 123p 55p")
    state = _replace_state(
        state,
        hand_with_red=state.players.hand_with_red.at[c_p].set(hand),
        hand=state.players.hand.at[c_p].set(Hand.to_34(hand)),
        **overrides,
    )
    return state, c_p


def _riichi_offered(state, c_p: int) -> bool:
    mask = _mask_after_draw(state, state.players.hand_with_red, jnp.int32(c_p), jnp.int8(tile("5p")), RENMEI)
    return bool(mask[Action.RIICHI])


def test_the_crafted_hand_can_declare_riichi() -> None:
    state, c_p = _ready()
    assert _riichi_offered(state, c_p)


@pytest.mark.parametrize("left, offered", [(0, False), (1, True), (2, True), (3, True), (4, True)])
def test_riichi_needs_only_a_tile_left_in_the_live_wall(left: int, offered: bool) -> None:
    """``left`` is the live wall after this draw. With none left this draw was the haitei tile,
    and the discard to come is the houtei tile."""
    state, c_p = _ready()
    state = _replace_state(state, next_deck_ix=jnp.int32(int(state.round_state.last_deck_ix) + left))
    assert _riichi_offered(state, c_p) == offered


@pytest.mark.parametrize("score", [10, 9, 0, -50])
def test_a_player_below_1000_points_may_still_declare_riichi(score: int) -> None:
    state, c_p = _ready()
    state = _replace_state(state, score=state.round_state.score.at[c_p].set(score))
    assert _riichi_offered(state, c_p)


def test_a_furiten_hand_may_declare_riichi() -> None:
    state, c_p = _ready()
    state = _replace_state(state, furiten_by_discard=state.players.furiten_by_discard.at[c_p].set(True))
    assert _riichi_offered(state, c_p)


def _after_closed_kan(wall_left_after_rinshan: int):
    """The dealer has declared a closed kan of 1m out of 1111m 234m 567m 99m 56p and takes the
    replacement tile 4p (then 234m 567m 99m 456p: discard 9m and wait on 9m)."""
    state = _init(State, jax.random.PRNGKey(5), RENMEI)
    c_p = int(state.current_player)
    hand = counts("234567m 99m 56p")
    last_in = int(state.round_state.last_deck_ix)
    state = _replace_state(
        state,
        hand_with_red=state.players.hand_with_red.at[c_p].set(hand),
        hand=state.players.hand.at[c_p].set(Hand.to_34(hand)),
        deck=state.round_state.deck.at[10].set(jnp.int8(tile("4p"))),
        n_kan_doras=jnp.int8(0),
        last_deck_ix=jnp.int8(last_in),
        # The kan moves the haitei line by one; this many live tiles are left after the draw.
        next_deck_ix=jnp.int32(last_in + 1 + wall_left_after_rinshan - 1),
    )
    return state, c_p


@pytest.mark.parametrize("left, offered", [(0, False), (1, True), (2, True), (5, True)])
def test_riichi_off_a_replacement_tile_needs_a_tile_left_in_the_live_wall(left: int, offered: bool) -> None:
    state, c_p = _after_closed_kan(left)
    out = _draw_rinshan(state, RENMEI)
    remaining = int(out.round_state.next_deck_ix) - int(out.round_state.last_deck_ix) + 1
    assert remaining == left
    assert bool(out.players.legal_action_mask[c_p, Action.RIICHI]) == offered


def _kan_offered_in_riichi(concealed: str, drawn: str) -> bool:
    """P0 declared riichi on ``concealed`` (13 tiles) and draws ``drawn``: is its closed kan offered?"""
    state = with_hands(default_state(), {0: concealed})  # the waits of the 13 tiles
    hand = state.players.hand_with_red[0].at[tile(drawn)].add(1)
    state = _replace_state(
        state,
        current_player=jnp.int8(0),
        riichi=state.players.riichi.at[0].set(True),
        hand_with_red=state.players.hand_with_red.at[0].set(hand),
        hand=state.players.hand.at[0].set(Hand.to_34(hand)),
        next_deck_ix=jnp.int32(60),
    )
    mask = _mask_after_draw_in_riichi(state, state.players.hand_with_red, jnp.int8(0), jnp.int8(tile(drawn)))
    assert bool(mask[Action.TSUMOGIRI])
    return bool(mask[KAN + tile(drawn)])


@pytest.mark.parametrize(
    "concealed, drawn",
    [
        ("111m 234m 456p 789p 9s", "1m"),  # 111m is a pon however the hand completes on 9s
        ("111m 456m 789p 23s 55s", "1m"),  # two waits, 1s and 4s; 111m stays a pon on both
        ("123p 555s 789s 11z 23m", "5s"),  # four black fives: no red five on these rules
        ("111222333m 456p 7s", "1m"),  # the wait stays 7s, though 123m 123m 123m is no reading now
    ],
)
def test_a_closed_kan_that_keeps_the_waits_is_offered_in_riichi(concealed: str, drawn: str) -> None:
    assert _kan_offered_in_riichi(concealed, drawn)


@pytest.mark.parametrize(
    "concealed, drawn",
    [
        ("1112m 345p 678p 999s", "1m"),  # 2m and 3m, then only 2m
        ("11123m 456p 789p 99s", "1m"),  # 1m 4m 9s, then 1m 4m
    ],
)
def test_a_closed_kan_that_changes_the_waits_is_not_offered_in_riichi(concealed: str, drawn: str) -> None:
    assert not _kan_offered_in_riichi(concealed, drawn)


def _declines_a_ron(*, in_riichi: bool):
    """P1 lets P0's discard, a winning tile, go."""
    x = 1
    base = default_state()
    mask = base.players.legal_action_mask
    declined = _pass(
        _replace_state(
            base,
            current_player=jnp.int8(x),
            last_player=jnp.int8(0),
            riichi=base.players.riichi.at[x].set(in_riichi),
            legal_action_mask=mask.at[x, Action.RON].set(True).at[x, Action.PASS].set(True),
        ),
        RENMEI,
    )
    return x, declined


def test_a_ron_let_go_in_riichi_keeps_the_player_furiten_for_the_round() -> None:
    x, declined = _declines_a_ron(in_riichi=True)
    assert bool(declined.players.furiten_by_pass[x])
    drawn = _draw(_replace_state(declined, current_player=jnp.int8(x), draw_next=True), RENMEI)
    assert bool(drawn.players.furiten_by_pass[x])


def test_a_ron_let_go_outside_riichi_lasts_until_the_players_next_draw() -> None:
    x, declined = _declines_a_ron(in_riichi=False)
    assert bool(declined.players.furiten_by_pass[x])
    drawn = _draw(_replace_state(declined, current_player=jnp.int8(x), draw_next=True), RENMEI)
    assert not bool(drawn.players.furiten_by_pass[x])


def test_a_tsumo_let_go_in_riichi_makes_the_player_furiten() -> None:
    """P0 is in riichi on a 5p single wait, draws 5p and discards it."""
    state = with_hands(default_state(), {0: "123m 456m 789m 123p 5p"})
    hand = state.players.hand_with_red[0].at[tile("5p")].add(1)
    state = _replace_state(
        state,
        current_player=jnp.int8(0),
        riichi=state.players.riichi.at[0].set(True),
        hand_with_red=state.players.hand_with_red.at[0].set(hand),
        hand=state.players.hand.at[0].set(Hand.to_34(hand)),
        last_draw=jnp.int8(tile("5p")),
        next_deck_ix=jnp.int32(60),
    )
    out = _discard(state, jnp.int32(Action.TSUMOGIRI), RENMEI)
    assert bool(out.players.furiten_by_discard[0])
