"""How a game under the rules of the 日本プロ麻雀連盟 (``RENMEI``) goes on and how it ends.

- 途中流局なし: no nine terminals, and four riichi, four winds or four kans by two players do not
  abort the round. After the fourth kan nobody makes another.
- The dealer keeps the deal on a win or a tenpai draw (ノーテン親流れ); there is no bust (トビなし),
  no アガリやめ / テンパイやめ at South 4, and no 西入: the game ends when the deal leaves South 4.
- 順位点 by how many players are 浮き (30,000 points or more):
    1人浮き +12 -1 -3 -8, 2人浮き +8 +4 -4 -8, 3人浮き +8 +3 +1 -12, nobody 浮き +8 +4 -4 -8,
  in thousands; tied players share the 順位点 of their places. The riichi sticks still on the
  table at the end are 供託: nobody gets them.
"""

import jax
import jax.numpy as jnp
import pytest

from mahjax.common.action import Action
from mahjax.common.logic import (
    _discard,
    _draw,
    _init,
    _mask_after_draw,
    _replace_state,
    _start_next_round_or_end_game,
)
from mahjax.common.tile import River, Tile
from mahjax.mahjong_4p.config import RENMEI
from mahjax.mahjong_4p.constants import FIRST_DRAW_IDX
from mahjax.mahjong_4p.state import State

from .helpers import STEP_KEY, compiled_env, counts, end_of_round_state, tile, with_hands

KAN = Tile.NUM_TILE_TYPE_WITH_RED


def _no_abortive_draw(state, player: int) -> None:
    assert not bool(state.round_state.terminated_round)
    assert not bool(state.players.legal_action_mask[:, Action.KYUUSHU].any())
    assert bool(state.players.legal_action_mask[player, Action.TSUMOGIRI])


def test_nine_terminals_are_not_offered() -> None:
    state = _init(State, jax.random.PRNGKey(0), RENMEI)
    c_p = int(state.current_player)
    hand = state.players.hand_with_red.at[c_p].set(counts("19m 19p 19s 1234z 2345m"))  # ten kinds
    mask = _mask_after_draw(state, hand, jnp.int32(c_p), jnp.int8(tile("5m")), RENMEI)
    assert not bool(mask[Action.KYUUSHU])
    assert bool(mask[Action.TSUMOGIRI])


def test_four_riichi_play_on() -> None:
    state = _init(State, jax.random.PRNGKey(0), RENMEI)
    state = _replace_state(
        state,
        riichi=jnp.array([True, True, True, False]),
        riichi_declared=state.players.riichi_declared.at[3].set(True),  # P3's riichi discard has passed
        last_player=jnp.int8(3),
        current_player=jnp.int8(0),
        draw_next=True,
        next_deck_ix=jnp.int32(60),
    )
    drawn = _draw(state, RENMEI)
    assert bool(drawn.players.riichi.all())
    _no_abortive_draw(drawn, 0)


def test_four_winds_play_on() -> None:
    """Everyone's first discard was East, and the dealer draws again."""
    state = _init(State, jax.random.PRNGKey(0), RENMEI)
    dealer = int(state.round_state.dealer)
    river = state.players.river
    for seat in range(4):
        river = River.add_discard(river, jnp.int8(tile("1z")), seat, 0, False, False)
    state = _replace_state(
        state,
        river=river,
        discard_counts=jnp.full(4, 1, dtype=jnp.int8),
        current_player=jnp.int8(dealer),
        last_player=jnp.int8((dealer + 3) % 4),
        draw_next=True,
        next_deck_ix=jnp.int32(FIRST_DRAW_IDX - 4),  # four draws made: the first go-around
    )
    _no_abortive_draw(_draw(state, RENMEI), dealer)


def test_four_kans_by_two_players_play_on_and_no_fifth_kan_is_offered() -> None:
    """P0 and P1 have two kans each; P1 discards after the fourth kan's replacement tile, and P2,
    who holds four 1s, draws."""
    state = _init(State, jax.random.PRNGKey(0), RENMEI)
    state = with_hands(state, {0: "123m 4m", 1: "456p 7z", 2: "1111s 234m 567p 789s", 3: "135m 135p 135s 2468m"})
    state = _replace_state(
        state,
        current_player=jnp.int8(1),
        n_kan=jnp.array([2, 2, 0, 0], dtype=jnp.int8),
        can_after_kan=True,
        next_deck_ix=jnp.int32(60),
        deck=state.round_state.deck.at[60].set(jnp.int8(tile("5z"))),  # P2's draw
    )
    discarded = _discard(state, jnp.int32(tile("7z")), RENMEI)
    assert not bool(discarded.round_state.terminated_round)
    assert int(discarded.current_player) == 2
    assert bool(discarded.round_state.draw_next)

    drawn = _draw(discarded, RENMEI)
    _no_abortive_draw(drawn, 2)
    assert not bool(drawn.players.legal_action_mask[2, KAN + tile("1s")])


def _next(state):
    return _start_next_round_or_end_game(state, jax.random.PRNGKey(0), RENMEI)


def _scores(*values):
    return jnp.array(values, dtype=jnp.int32)


def test_a_player_below_zero_does_not_end_the_game() -> None:
    state = end_of_round_state(compiled_env(RENMEI), round=jnp.int8(4), score=_scores(-50, 450, 400, 400))
    out = _next(state)
    assert not bool(out.terminated)
    assert int(out.round_state.round) == 5
    assert out.round_state.score.tolist() == [-50, 450, 400, 400]


def test_the_dealer_plays_on_after_winning_south_four_in_the_lead() -> None:
    state = end_of_round_state(
        compiled_env(RENMEI), score=_scores(400, 300, 260, 240), has_won=jnp.zeros(4, dtype=jnp.bool_).at[0].set(True)
    )
    out = _next(state)
    assert not bool(out.terminated)
    assert (int(out.round_state.round), int(out.round_state.dealer), int(out.round_state.honba)) == (7, 0, 1)


def test_the_dealer_plays_on_tenpai_at_south_four_in_the_lead() -> None:
    env = compiled_env(RENMEI)
    tenpai = jnp.zeros_like(env.init(jax.random.PRNGKey(7)).players.can_win).at[0, 0].set(True)
    out = _next(end_of_round_state(env, score=_scores(400, 300, 260, 240), can_win=tenpai))
    assert not bool(out.terminated)
    assert (int(out.round_state.round), int(out.round_state.dealer), int(out.round_state.honba)) == (7, 0, 1)


def test_the_game_ends_when_the_deal_leaves_south_four_even_if_nobody_has_30000() -> None:
    out = _next(end_of_round_state(compiled_env(RENMEI), score=_scores(290, 290, 290, 290), kyotaku=jnp.int8(4)))
    assert bool(out.terminated)


def test_a_non_dealer_win_at_south_four_ends_the_game() -> None:
    state = end_of_round_state(
        compiled_env(RENMEI), score=_scores(250, 350, 300, 300), has_won=jnp.zeros(4, dtype=jnp.bool_).at[1].set(True)
    )
    assert bool(_next(state).terminated)


def test_the_game_goes_on_before_south_four() -> None:
    out = _next(end_of_round_state(compiled_env(RENMEI), round=jnp.int8(6), score=_scores(450, 280, 250, 220)))
    assert not bool(out.terminated)
    assert int(out.round_state.round) == 7


def test_an_east_game_ends_when_the_deal_leaves_east_four() -> None:
    env = compiled_env(RENMEI, round_mode="east")
    assert bool(_next(end_of_round_state(env, round=jnp.int8(3), score=_scores(450, 280, 250, 220))).terminated)
    assert not bool(_next(end_of_round_state(env, round=jnp.int8(2), score=_scores(450, 280, 250, 220))).terminated)


@pytest.mark.parametrize(
    "score, kyotaku, final",
    [
        ([450, 280, 250, 220], 0, [570, 270, 220, 140]),  # 1人浮き: +12 -1 -3 -8
        ([400, 320, 260, 220], 0, [480, 360, 220, 140]),  # 2人浮き: +8 +4 -4 -8
        ([350, 330, 310, 210], 0, [430, 360, 320, 90]),  # 3人浮き: +8 +3 +1 -12
        ([210, 310, 330, 350], 0, [90, 320, 360, 430]),  # the places, not the seats
        ([360, 300, 300, 240], 0, [440, 320, 320, 120]),  # 30,000 is 浮き (3人浮き); 2nd and 3rd tie
        ([295, 290, 285, 270], 6, [375, 330, 245, 190]),  # nobody 浮き: +8 +4 -4 -8
        ([350, 350, 250, 250], 0, [410, 410, 190, 190]),  # tied places share their 順位点
        ([450, 250, 250, 250], 0, [570, 210, 210, 210]),
        ([400, 300, 260, 220], 2, [480, 340, 220, 140]),  # the 2 sticks left are 供託, not the top's
    ],
)
def test_the_uma_follows_how_many_players_have_30000_or_more(score, kyotaku, final) -> None:
    state = end_of_round_state(compiled_env(RENMEI), score=_scores(*score), kyotaku=jnp.int8(kyotaku))
    out = _next(state)
    assert bool(out.terminated)
    assert out.round_state.score.tolist() == final
    assert out.rewards.tolist() == [f - s for f, s in zip(final, score)]


@pytest.mark.parametrize("init_wind", [[0, 1, 2, 3], [2, 3, 0, 1], [3, 2, 1, 0]])
def test_the_seats_do_not_break_a_tie(init_wind) -> None:
    state = end_of_round_state(
        compiled_env(RENMEI), score=_scores(350, 250, 350, 250), init_wind=jnp.array(init_wind, dtype=jnp.int8)
    )
    assert _next(state).round_state.score.tolist() == [410, 190, 410, 190]


def test_the_round_end_confirmed_by_dummy_gives_the_same_final_score() -> None:
    env = compiled_env(RENMEI, round_end="confirm")
    out = env.step(end_of_round_state(env, score=_scores(450, 280, 250, 220)), jnp.int32(Action.DUMMY), STEP_KEY)
    assert bool(out.terminated)
    assert out.round_state.score.tolist() == [570, 270, 220, 140]
