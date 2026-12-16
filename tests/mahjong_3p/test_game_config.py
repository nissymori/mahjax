"""The rules of ``GameConfig`` at the 3-player table: the uma has three places, and the end of a
game follows the rules the same way as at four players (35,000 to start and 40,000 to return)."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest

from mahjax.common.action import Action
from mahjax.common.logic import _replace_state, _start_next_round_or_end_game
from mahjax.mahjong_3p.config import RED
from mahjax.mahjong_3p.env import Mahjong3p
from mahjax.mahjong_4p.config import TENHOU
from mahjax.mahjong_4p.env import Mahjong4p

UMA = (20_000, 0, -20_000)
# By how many players end at 40,000 or more: nobody, one, two, all three.
UKI_UMA = ((10_000, 0, -10_000), (15_000, -5_000, -10_000), (10_000, 5_000, -15_000), (0, 0, 0))
LEAGUE_LIKE = dataclasses.replace(
    RED,
    uma=UMA,
    split_tied_uma=True,
    bust_ends_game=False,
    enable_agari_yame=False,
    enable_extra_rounds=False,
    leftover_sticks_to_top=False,
)


def test_the_uma_has_a_place_for_each_player() -> None:
    assert Mahjong3p(game_config=dataclasses.replace(RED, uma=UMA)).order_points == [200, 0, -200]
    Mahjong3p(game_config=dataclasses.replace(RED, uki_uma=UKI_UMA))
    with pytest.raises(ValueError, match="uma"):
        Mahjong3p(game_config=dataclasses.replace(RED, uma=(30_000, 10_000, -10_000, -30_000)))
    with pytest.raises(ValueError, match="uma"):
        Mahjong4p(game_config=dataclasses.replace(TENHOU, uma=UMA))
    with pytest.raises(ValueError, match="uki_uma"):  # a row for each player, and one for nobody
        Mahjong3p(game_config=dataclasses.replace(RED, uki_uma=UKI_UMA[:3]))
    with pytest.raises(ValueError, match="uki_uma"):
        Mahjong3p(game_config=dataclasses.replace(RED, uki_uma=tuple(row + (0,) for row in UKI_UMA)))


def _end(config, *, score, kyotaku=0, round_=None):
    """The last regular round of a half game (or ``round_``) has just ended in an exhaustive draw with
    every player noten, the deal passing; the next round starts or the game ends."""
    env = Mahjong3p(game_config=config, round_mode="half")
    state = env.init(jax.random.PRNGKey(7))
    mask = jnp.zeros_like(state.players.legal_action_mask).at[:, Action.DUMMY].set(True)
    state = _replace_state(
        state,
        dealer=jnp.int8(0),
        current_player=jnp.int8(0),
        round=jnp.int8(env.round_limit if round_ is None else round_),
        round_limit=jnp.int8(env.round_limit),
        honba=jnp.int32(0),
        kyotaku=jnp.int8(kyotaku),
        dummy_count=jnp.int8(0),
        has_won=jnp.zeros(3, dtype=jnp.bool_),
        can_win=jnp.zeros_like(state.players.can_win),
        score=jnp.array(score, dtype=jnp.int32),
        terminated_round=True,
        draw_next=False,
        legal_action_mask=mask,
    )
    return _start_next_round_or_end_game(state, jax.random.PRNGKey(0), config)


@pytest.mark.parametrize(
    "config, score, kyotaku, final",
    [
        # +20 0 -20; the stick left is 供託.
        (LEAGUE_LIKE, [450, 350, 240], 1, [650, 350, 40]),
        # The two at the top share the uma of 1st and 2nd.
        (LEAGUE_LIKE, [400, 400, 250], 0, [500, 500, 50]),
        # One player at 40,000 or more: +15 -5 -10.
        (dataclasses.replace(LEAGUE_LIKE, uma=None, uki_uma=UKI_UMA), [450, 350, 250], 0, [600, 300, 150]),
        # Tenhou's: no uma, and the stick left goes to the top.
        (RED, [450, 350, 240], 1, [460, 350, 240]),
    ],
)
def test_the_end_of_a_game_follows_the_rules(config, score, kyotaku: int, final) -> None:
    out = _end(config, score=score, kyotaku=kyotaku)
    assert bool(out.terminated)
    assert out.round_state.score.tolist() == final


def test_nobody_at_40000_plays_on_only_with_extra_rounds() -> None:
    assert not bool(_end(RED, score=[390, 350, 310]).terminated)  # 西入
    assert bool(_end(LEAGUE_LIKE, score=[390, 350, 310]).terminated)


def test_a_player_below_zero_ends_the_game_only_with_bust() -> None:
    assert bool(_end(RED, score=[700, 400, -50], round_=2).terminated)
    assert not bool(_end(LEAGUE_LIKE, score=[700, 400, -50], round_=2).terminated)
