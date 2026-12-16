"""Points under the rules of the 日本プロ麻雀連盟 (``RENMEI``).

- 30符4翻 and 60符3翻 are 7,700 (dealer 11,600): no 切り上げ満貫.
- 11翻 and up is a 三倍満: no 数え役満.
- Yakuman that overlap are paid double (ダブル役満); a single wait does not make a second one.
- The pair of the double wind (連風牌) is 2 fu.
- A rinshan tsumo has the tsumo fu, and an open kan's rinshan tsumo is a tsumo all three pay.
- 緑一色 needs no 發.
- No ippatsu, no kan dora; the noten players pay 3,000 between them, and there is no 流し満貫.
"""

import jax
import jax.numpy as jnp
import pytest

from mahjax.common.action import Action
from mahjax.common.logic import (
    _abortive_draw_normal,
    _accept_riichi,
    _discard,
    _draw_rinshan,
    _init,
    _kan,
    _replace_state,
    _ron,
    _tsumo,
    _turn_over_kan_dora,
)
from mahjax.common.meld import Meld
from mahjax.common.tile import Tile
from mahjax.common.yaku import Yaku
from mahjax.mahjong_4p.config import RENMEI
from mahjax.mahjong_4p.state import State, default_state

from .helpers import tile, with_hands

NO_INDICATOR = jnp.full(5, -1, dtype=jnp.int8)


def _win(fan: int, fu: int, *, winner: int = 1, discarder: int = 2, dealer: int = 0):
    """P1 wins with ``fan`` han and ``fu`` fu, by tsumo or on P2's discard; P0 deals."""
    base = default_state()
    return _replace_state(
        base,
        current_player=jnp.int8(winner),
        last_player=jnp.int8(discarder),
        dealer=jnp.int8(dealer),
        next_deck_ix=jnp.int32(50),  # mid-wall: neither the first go-around nor the last tile
        fan=base.players.fan.at[winner, 0].set(jnp.int32(fan)),
        fu=base.players.fu.at[winner, 0].set(jnp.int32(fu)),
    )


@pytest.mark.parametrize("fan, fu", [(4, 30), (3, 60)])
def test_30_fu_4_han_is_7700_and_not_a_mangan(fan: int, fu: int) -> None:
    assert _ron(_win(fan, fu), RENMEI).rewards.tolist() == [0, 77, -77, 0]
    assert _ron(_win(fan, fu, dealer=1), RENMEI).rewards.tolist() == [0, 116, -116, 0]
    assert _tsumo(_win(fan, fu), RENMEI).rewards.tolist() == [-39, 79, -20, -20]  # 2,000 / 3,900
    assert _tsumo(_win(fan, fu, dealer=1), RENMEI).rewards.tolist() == [-39, 117, -39, -39]  # 3,900 all


@pytest.mark.parametrize("fan, points", [(5, 80), (6, 120), (8, 160), (10, 160)])
def test_the_limits_below_eleven_han(fan: int, points: int) -> None:
    assert _ron(_win(fan, 40), RENMEI).rewards.tolist() == [0, points, -points, 0]


@pytest.mark.parametrize("fan", [11, 12, 13, 14, 20])
def test_eleven_han_and_up_is_a_sanbaiman_never_a_counted_yakuman(fan: int) -> None:
    assert _ron(_win(fan, 40), RENMEI).rewards.tolist() == [0, 240, -240, 0]
    assert _ron(_win(fan, 40, dealer=1), RENMEI).rewards.tolist() == [0, 360, -360, 0]
    assert _tsumo(_win(fan, 40), RENMEI).rewards.tolist() == [-120, 240, -60, -60]  # 6,000 / 12,000


def _judge(state, seat: int, *, is_ron: bool):
    _, fan, fu = Yaku.judge(state.players.hand_with_red[seat], jnp.bool_(is_ron), seat, state)
    return int(fan), int(fu)


def test_yakuman_that_overlap_are_paid_double() -> None:
    """Big three dragons and all honors: P0 has ponned White and wins on a South single wait."""
    base = default_state()
    state = with_hands(base, {0: "666z 777z 111z 2z"})
    state = _replace_state(
        state,
        melds=base.players.melds.at[0, 0].set(Meld.init(Action.PON, tile("5z"), 1)),
        meld_counts=base.players.meld_counts.at[0].set(1),
        is_hand_concealed=base.players.is_hand_concealed.at[0].set(False),
        target=jnp.int8(tile("2z")),
    )
    assert _judge(state, 0, is_ron=True) == (2, 0)  # two yakuman, fu 0 marks a yakuman

    won = _replace_state(
        state,
        current_player=jnp.int8(0),
        last_player=jnp.int8(2),
        dealer=jnp.int8(3),
        next_deck_ix=jnp.int32(50),
        fan=state.players.fan.at[0, 0].set(jnp.int32(2)),
        fu=state.players.fu.at[0, 0].set(jnp.int32(0)),
    )
    assert _ron(won, RENMEI).rewards.tolist() == [640, 0, -640, 0]  # 64,000


def test_four_concealed_pons_on_a_single_wait_is_one_yakuman() -> None:
    state = with_hands(default_state(), {0: "111m 999m 111p 999p 1z"})
    state = _replace_state(state, target=jnp.int8(tile("1z")))
    assert _judge(state, 0, is_ron=True) == (1, 0)


@pytest.mark.parametrize("round_, seat, pair", [(0, 0, "11z"), (4, 1, "22z")])
def test_the_pair_of_the_double_wind_is_2_fu(round_: int, seat: int, pair: str) -> None:
    """East 1 as East, South 1 as South: 111m 456m 789p 34s and the double wind pair, and the player
    before discards 2s. 20 + 10 (concealed ron) + 8 (111m) + 2 (the pair) = 40 fu; 4 fu for the pair
    would make it 50."""
    discarder = (seat + 3) % 4
    state = with_hands(default_state(), {seat: f"111m 456m 789p 34s {pair}", discarder: "2s 999p 777z 666z 555z 3z"})
    state = _replace_state(state, round=jnp.int8(round_), current_player=jnp.int8(discarder), next_deck_ix=jnp.int32(60))
    discarded = _discard(state, jnp.int32(tile("2s")), RENMEI)
    assert bool(discarded.players.can_win[seat, tile("2s")])
    assert int(discarded.players.fu[seat, 0]) == 40  # the ron on the discard


def test_a_rinshan_tsumo_counts_the_tsumo_fu() -> None:
    """P0 (P1 deals) holds 5555m 222p 678s 34m 99s, kans the 5m and draws 2m from the dead wall:
    20 + 2 (tsumo) + 16 (closed kan) + 4 (222p) = 42, so 50 fu; without the tsumo fu it would be 40.
    Concealed tsumo and rinshan, 2 han 50 fu: 800 / 1,600."""
    base = default_state()
    state = with_hands(base, {0: "5555m 222p 678s 34m 99s"})
    state = _replace_state(
        state,
        current_player=jnp.int8(0),
        dealer=jnp.int8(1),
        next_deck_ix=jnp.int32(60),
        deck=base.round_state.deck.at[10].set(jnp.int8(tile("2m"))),
        dora_indicators=NO_INDICATOR,
    )

    drawn = _draw_rinshan(_kan(state, jnp.int32(Tile.NUM_TILE_TYPE_WITH_RED + tile("5m")), RENMEI), RENMEI)

    assert bool(drawn.players.legal_action_mask[0, Action.TSUMO])
    assert int(drawn.players.fu[0, 0]) == 50
    assert _tsumo(drawn, RENMEI).rewards.tolist() == [32, -16, -8, -8]


def test_an_open_kans_rinshan_tsumo_is_paid_by_all_three() -> None:
    """P3 discards 7p; P0 (P2 deals) makes an open kan with 777p and draws 5s, its single wait,
    from the dead wall: rinshan, 1 han 40 fu (20 + 2 tsumo + 8 open kan + 2 single wait), 400 / 700.
    The discarder of the kan's tile pays only its own share (大明槓の責任払いなし)."""
    base = default_state()
    state = with_hands(base, {0: "777p 123m 456m 789s 5s"})
    state = _replace_state(
        state,
        current_player=jnp.int8(0),
        last_player=jnp.int8(3),
        target=jnp.int8(tile("7p")),
        dealer=jnp.int8(2),
        next_deck_ix=jnp.int32(60),
        discard_counts=base.players.discard_counts.at[3].set(1),
        deck=base.round_state.deck.at[10].set(jnp.int8(tile("5s"))),
        dora_indicators=NO_INDICATOR,
    )

    drawn = _draw_rinshan(_kan(state, jnp.int32(Action.OPEN_KAN), RENMEI), RENMEI)

    assert bool(drawn.players.legal_action_mask[0, Action.TSUMO])
    assert _tsumo(drawn, RENMEI).rewards.tolist() == [15, -4, -7, -4]


def test_all_green_needs_no_green_dragon() -> None:
    state = with_hands(default_state(), {0: "222s 33s 44s 666s 888s"})
    state = _replace_state(state, last_draw=jnp.int8(tile("2s")))
    assert _judge(state, 0, is_ron=False) == (1, 0)  # 234s 234s 22s 666s 888s


def test_riichi_gives_no_ippatsu_and_a_kan_turns_over_no_indicator() -> None:
    state = _init(State, jax.random.PRNGKey(0), RENMEI)
    declared = _replace_state(
        state, last_player=jnp.int8(2), riichi_declared=state.players.riichi_declared.at[2].set(True)
    )
    accepted = _accept_riichi(declared, RENMEI)
    assert bool(accepted.players.riichi[2])
    assert not bool(accepted.players.ippatsu.any())

    kanned = _turn_over_kan_dora(state, RENMEI)
    assert bool(jnp.all(kanned.round_state.dora_indicators == state.round_state.dora_indicators))
    assert bool(jnp.all(kanned.round_state.ura_dora_indicators == -1))


@pytest.mark.parametrize(
    "tenpai, expected",
    [
        ([False, True, False, False], [-10, 30, -10, -10]),
        ([True, True, False, False], [15, 15, -15, -15]),
        ([True, True, True, False], [10, 10, 10, -30]),
        ([False, False, False, False], [0, 0, 0, 0]),
        ([True, True, True, True], [0, 0, 0, 0]),
    ],
)
def test_the_noten_players_pay_3000_and_there_is_no_nagashi_mangan(tenpai, expected) -> None:
    """P0's river is all terminals and honors, none called: still only the noten payments."""
    base = default_state()
    state = _replace_state(
        base,
        dealer=jnp.int8(0),
        can_win=base.players.can_win.at[:, 0].set(jnp.array(tenpai)),
        has_nagashi_mangan=jnp.array([True, False, False, False]),
    )
    assert _abortive_draw_normal(state, RENMEI).rewards.tolist() == expected
