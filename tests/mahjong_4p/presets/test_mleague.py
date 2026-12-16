"""Mリーグ (``MLEAGUE``): the rules of its 公式戦ルール (https://m-league.jp/about/) that take more than one
scene. Where it differs from the other presets in one scene, ``test_presets`` has it.

- パオ (第8章第1条): "ツモアガったら責任払い、別の放銃者がいたら折半払いとなる。" "積み場は鳴かせた者が負担する。"
  In a double yakuman, "まず確定させた役満と積み棒ぶんを鳴かせた者が支払い、その後通常のやりとりをする。"
  四槓子: the player whose discard made the fourth kan, an open kan, is liable.
- 聴牌 (第3章第11条2): "聴牌とはアガリが可能となった状態だが、自己の手牌・副露牌でアガリ牌が消去されている
  場合は認められない。" Tenhou looks at the concealed hand only.

In the pao tests P1 wins, P0 deals and one honba is on the table.
"""

import jax.numpy as jnp
import pytest

from mahjax.common.action import Action
from mahjax.common.logic import _abortive_draw_normal, _replace_state, _ron, _tsumo, _will_dealer_continue
from mahjax.common.meld import Meld
from mahjax.common.tile import Tile
from mahjax.mahjong_4p.config import MLEAGUE, RENMEI, TENHOU
from mahjax.mahjong_4p.state import default_state

from .helpers import tile, with_hands
from .test_renmei_pao import _fourth_kan_by_open_kan

KAN = Tile.NUM_TILE_TYPE_WITH_RED  # a closed or added kan of tile type t is KAN + t

# P1's sets (a meld's src is the discarder's seat after P1's): White off P3, Green off P0, then Red,
# the third dragon, an open kan off P2. P2 (西家) made big three dragons certain.
DRAGONS = [(Action.PON, "5z", 2), (Action.PON, "6z", 3), (Action.OPEN_KAN, "7z", 1)]


def _won(*, yakuman: int, discarder: int):
    """P1 (南家) wins a ``yakuman``-fold yakuman with ``DRAGONS``, on ``discarder``'s tile for a ron."""
    base = default_state()
    slots = base.players.melds
    for i, (action, tile_text, src) in enumerate(DRAGONS):
        slots = slots.at[1, i].set(Meld.init(action, tile(tile_text), src))
    return _replace_state(
        base,
        current_player=jnp.int8(1),
        last_player=jnp.int8(discarder),
        dealer=jnp.int8(0),
        honba=jnp.int32(1),
        next_deck_ix=jnp.int32(50),
        melds=slots,
        meld_counts=base.players.meld_counts.at[1].set(len(DRAGONS)),
        is_hand_concealed=base.players.is_hand_concealed.at[1].set(False),
        fan=base.players.fan.at[1, 0].set(jnp.int32(yakuman)),
        fu=base.players.fu.at[1, 0].set(jnp.int32(0)),  # fu 0: a yakuman
    )


def test_a_double_yakuman_tsumo_pays_as_in_the_rule_books_example() -> None:
    """第8章第1条3: 一本場, 西家 made 南家's 大三元 certain and 南家 tsumos 大三元・字一色:
    "東家16000、西家32300+8000、北家8000". 西家 pays the yakuman it made certain and the honba; the other
    yakuman is a tsumo like any."""
    assert _tsumo(_won(yakuman=2, discarder=3), MLEAGUE).rewards.tolist() == [-160, 643, -403, -80]
    # 連盟 has everyone pay a honba of a double yakuman tsumo.
    assert _tsumo(_won(yakuman=2, discarder=3), RENMEI).rewards.tolist() == [-161, 643, -401, -81]


def test_a_double_yakuman_ron_splits_only_the_yakuman_made_certain() -> None:
    """北家 deals in a 64,000 double yakuman: 西家 pays half of the yakuman it made certain and the
    honba, 北家 the other half and the other yakuman. The rule book's example is a tsumo; this is its
    "折半払い" of the yakuman made certain, and the "通常のやりとり" of the rest."""
    assert _ron(_won(yakuman=2, discarder=3), MLEAGUE).rewards.tolist() == [0, 643, -163, -480]


def test_a_yakuman_ron_dealt_in_by_the_liable_player_is_theirs_alone() -> None:
    assert _ron(_won(yakuman=1, discarder=2), MLEAGUE).rewards.tolist() == [0, 323, -323, 0]


@pytest.mark.parametrize("preset, ron", [(RENMEI, [323, -160, 0, -163]), (MLEAGUE, [323, -163, 0, -160])])
def test_the_four_kans_liability_splits_a_later_ron(preset, ron) -> None:
    """P0 (P2 deals) made its fourth kan, an open kan, off P1's 9p and wins on P3's 1z later: P1 and
    P3 pay 16,000 each, and P1 the honba under Mリーグ ("積み場は鳴かせた者が負担する"), P3 under 連盟."""
    drawn = _fourth_kan_by_open_kan("2z", honba=1, game_config=preset)
    assert int(drawn.players.n_kan[0]) == 4
    state = _replace_state(
        drawn,
        current_player=jnp.int8(0),
        last_player=jnp.int8(3),
        target=jnp.int8(tile("1z")),
        fan=drawn.players.fan.at[0, 0].set(jnp.int32(1)),
        fu=drawn.players.fu.at[0, 0].set(jnp.int32(0)),
    )
    assert _ron(state, preset).rewards.tolist() == ron


# P1's meld and concealed hand at an exhaustive draw, where P1 waits on 7m alone, and whether P1 is
# tenpai on Tenhou and in Mリーグ.
WAITS_ON_7M = {
    # The fourth 7m, by a single wait, next to P1's pon of 7m: every 7m is P1's.
    "single wait next to a pon": ((Action.PON, "7m", 2), "7m 123p 456p 789s", True, False),
    # 68m next to P1's closed kan of 7m: every 7m is P1's.
    "closed wait next to a closed kan": ((KAN + tile("7m"), "7m", 0), "68m 123p 456p 11z", True, False),
    # 68m next to P1's pon of 7m: one 7m is still out there.
    "closed wait next to a pon": ((Action.PON, "7m", 2), "68m 123p 456p 11z", True, True),
}


@pytest.mark.parametrize("case", list(WAITS_ON_7M))
def test_a_wait_on_a_tile_the_player_holds_all_four_of_is_no_tenpai(case: str) -> None:
    (action, tile_text, src), hand, *tenpai_by_preset = WAITS_ON_7M[case]
    base = with_hands(default_state(), {1: hand})
    state = _replace_state(
        base,
        dealer=jnp.int8(1),
        melds=base.players.melds.at[1, 0].set(Meld.init(action, tile(tile_text), src)),
        meld_counts=base.players.meld_counts.at[1].set(1),
        has_nagashi_mangan=jnp.zeros(4, dtype=jnp.bool_),
    )
    assert bool(state.players.can_win[1, tile("7m")])  # the hand itself waits on 7m
    for preset, tenpai in zip((TENHOU, MLEAGUE), tenpai_by_preset):
        # P1 alone tenpai takes the 3,000 of the noten payments; nobody tenpai, nothing moves.
        expected = [-10, 30, -10, -10] if tenpai else [0, 0, 0, 0]
        assert _abortive_draw_normal(state, preset).rewards.tolist() == expected, preset
        assert bool(_will_dealer_continue(state, preset)) == tenpai  # P1 deals
