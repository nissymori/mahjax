"""The rule presets side by side (``mahjax.mahjong_4p.config``): each test sets one scene under every
preset and checks what each rule book says, where 天鳳 (``TENHOU``), 連盟 (``RENMEI``), 最高位戦
(``SAIKOUISEN``), 協会 (``KYOUKAI``) and Mリーグ (``MLEAGUE``) differ.

Sources: 最高位戦競技規定 (2024-12-05) and https://saikouisen.com/about/rules/ (最高位戦);
https://npm2001.com/about/rule/ (協会); Mリーグの公式戦ルール, https://m-league.jp/about/ (Mリーグ). The
rules of 連盟 and the rest of Mリーグ's have their own tests (``test_renmei_*``, ``test_mleague``).
"""

import dataclasses

import jax
import jax.numpy as jnp
import pytest

import mahjax
from mahjax.common.action import Action
from mahjax.common.config import GameConfig
from mahjax.common.logic import (
    _abortive_draw_normal,
    _accept_riichi,
    _chi,
    _discard,
    _draw_rinshan,
    _init,
    _kan,
    _mask_after_draw,
    _replace_state,
    _ron,
    _start_next_round_or_end_game,
    _tsumo,
    _will_dealer_continue,
)
from mahjax.common.meld import Meld
from mahjax.common.tile import Tile
from mahjax.mahjong_4p.config import KYOUKAI, MLEAGUE, NO_RED, RENMEI, SAIKOUISEN, TENHOU
from mahjax.mahjong_4p.env import Mahjong4p
from mahjax.mahjong_4p.state import State, default_state

from .helpers import compiled_env, counts, end_of_round_state, tile, with_hands

LEAGUES = [RENMEI, SAIKOUISEN, KYOUKAI, MLEAGUE]
KAN = Tile.NUM_TILE_TYPE_WITH_RED  # a closed or added kan of tile type t is KAN + t
NAME_OF = {
    TENHOU: "tenhou",
    NO_RED: "no_red",
    RENMEI: "renmei",
    SAIKOUISEN: "saikouisen",
    KYOUKAI: "kyoukai",
    MLEAGUE: "mleague",
}


def _name(value):
    """The name of a preset, for the test ids; pytest's own id for any other value."""
    return NAME_OF.get(value) if isinstance(value, GameConfig) else None


def test_the_envs_play_tenhous_presets() -> None:
    """``red_4p`` and ``no_red_4p`` play the Tenhou presets; the other presets are configs to pass."""
    assert mahjax.make("red_4p").game_config == TENHOU
    assert mahjax.make("no_red_4p").game_config == NO_RED
    for preset in (RENMEI, SAIKOUISEN, KYOUKAI, MLEAGUE):
        env = Mahjong4p(game_config=preset)
        assert env.game_config is preset
        assert env.num_players == 4


@pytest.mark.parametrize(
    "preset, points, reds",
    [(TENHOU, 250, 3), (RENMEI, 300, 0), (SAIKOUISEN, 300, 0), (KYOUKAI, 250, 0), (MLEAGUE, 250, 3)],
    ids=_name,
)
def test_the_points_to_start_and_the_red_fives(preset, points: int, reds: int) -> None:
    state = _init(State, jax.random.PRNGKey(0), preset)
    assert state.round_state.score.tolist() == [points] * 4
    assert int((state.round_state.deck >= Tile.NUM_TILE_TYPE).sum()) == reds


@pytest.mark.parametrize(
    "preset, ura_and_ippatsu",
    [(TENHOU, True), (RENMEI, False), (SAIKOUISEN, True), (KYOUKAI, True), (MLEAGUE, True)],
    ids=_name,
)
def test_ura_dora_and_ippatsu(preset, ura_and_ippatsu: bool) -> None:
    state = _init(State, jax.random.PRNGKey(0), preset)
    assert (int(state.round_state.ura_dora_indicators[0]) >= 0) == ura_and_ippatsu
    declared = _replace_state(
        state, last_player=jnp.int8(2), riichi_declared=state.players.riichi_declared.at[2].set(True)
    )
    assert bool(_accept_riichi(declared, preset).players.ippatsu[2]) == ura_and_ippatsu


def _win(fan: int, fu: int, *, dealer: int = 0, honba: int = 0, melds=()):
    """P1 wins with ``fan`` han and ``fu`` fu, by tsumo or on P2's discard."""
    base = default_state()
    slots = base.players.melds
    for i, (action, tile_text, src) in enumerate(melds):
        slots = slots.at[1, i].set(Meld.init(action, tile(tile_text), src))
    return _replace_state(
        base,
        current_player=jnp.int8(1),
        last_player=jnp.int8(2),
        dealer=jnp.int8(dealer),
        honba=jnp.int32(honba),
        next_deck_ix=jnp.int32(50),
        melds=slots,
        meld_counts=base.players.meld_counts.at[1].set(len(melds)),
        fan=base.players.fan.at[1, 0].set(jnp.int32(fan)),
        fu=base.players.fu.at[1, 0].set(jnp.int32(fu)),
    )


@pytest.mark.parametrize(
    "preset, ron, dealer_ron",
    [(TENHOU, 77, 116), (RENMEI, 77, 116), (SAIKOUISEN, 80, 120), (KYOUKAI, 80, 120), (MLEAGUE, 80, 120)],
    ids=_name,
)
def test_7700_is_rounded_up_to_a_mangan_by_all_but_tenhou_and_renmei(preset, ron: int, dealer_ron: int) -> None:
    """Mリーグ counts 2 han of 場ゾロ in: "30符6翻は切り上げ満貫とする", and 60 fu its 5翻 is a mangan too."""
    for fan, fu in ((4, 30), (3, 60), (2, 120)):  # all 1,920 basic points
        assert _ron(_win(fan, fu), preset).rewards.tolist() == [0, ron, -ron, 0]
        assert _ron(_win(fan, fu, dealer=1), preset).rewards.tolist() == [0, dealer_ron, -dealer_ron, 0]


@pytest.mark.parametrize(
    "preset, points", [(TENHOU, 320), (RENMEI, 240), (SAIKOUISEN, 240), (KYOUKAI, 240), (MLEAGUE, 240)], ids=_name
)
def test_thirteen_han_is_a_yakuman_on_tenhou_only(preset, points: int) -> None:
    assert _ron(_win(13, 40), preset).rewards.tolist() == [0, points, -points, 0]


@pytest.mark.parametrize(
    "preset, payments",
    [
        (TENHOU, [15, -4, -7, -4]),  # the kan's indicator turns over at the discard
        (RENMEI, [15, -4, -7, -4]),  # no kan dora
        (SAIKOUISEN, [52, -13, -26, -13]),  # it turns over before the replacement tile: two dora
        (KYOUKAI, [52, -13, -26, -13]),
        (MLEAGUE, [52, -13, -26, -13]),  # "槓子の開示が確認された時点で発生"
    ],
    ids=_name,
)
def test_an_open_kans_indicator_counts_for_its_rinshan_tsumo_where_it_turns_over_at_once(preset, payments) -> None:
    """P3 discards 7p; P0 (P2 deals) makes an open kan with 777p and draws 5s, its single wait, from the
    dead wall. The kan's indicator is 4s, so the 5s pair is two dora where it counts: rinshan and two
    dora, 3 han 40 fu (1,300 / 2,600); rinshan alone is 1 han 40 fu (400 / 700)."""
    base = default_state()
    state = with_hands(base, {0: "777p 123m 456m 789s 5s"})
    deck = base.round_state.deck.at[10].set(jnp.int8(tile("5s"))).at[7].set(jnp.int8(tile("4s")))
    state = _replace_state(
        state,
        current_player=jnp.int8(0),
        last_player=jnp.int8(3),
        target=jnp.int8(tile("7p")),
        dealer=jnp.int8(2),
        next_deck_ix=jnp.int32(60),
        discard_counts=base.players.discard_counts.at[3].set(1),
        deck=deck,
        dora_indicators=jnp.array([tile("1z"), -1, -1, -1, -1], dtype=jnp.int8),
    )
    drawn = _draw_rinshan(_kan(state, jnp.int32(Action.OPEN_KAN), preset), preset)
    assert bool(drawn.players.legal_action_mask[0, Action.TSUMO])
    assert _tsumo(drawn, preset).rewards.tolist() == payments
    turned_over = int(drawn.round_state.dora_indicators[1]) == tile("4s")
    assert turned_over == preset.kan_dora_at_once


# P1's open sets: White off P3, Green off P0, then Red, the third dragon, an open kan off P2 (a meld's
# src is the discarder's seat after P1's). P2 made big three dragons certain.
DRAGONS = [(Action.PON, "5z", 2), (Action.PON, "6z", 3), (Action.OPEN_KAN, "7z", 1)]


@pytest.mark.parametrize(
    "preset, ron, tsumo",
    [
        # P1 wins a yakuman with one honba up; P3 deals; P2, who is liable, deals in the ron.
        (TENHOU, [0, 323, -323, 0], [0, 323, -323, 0]),
        (NO_RED, [0, 323, -323, 0], [-81, 323, -81, -161]),  # no pao
        (RENMEI, [0, 323, -323, 0], [0, 323, -323, 0]),
        (SAIKOUISEN, [0, 323, -323, 0], [-81, 323, -81, -161]),  # no pao
        (KYOUKAI, [0, 323, -323, 0], [-81, 323, -81, -161]),  # no pao
        (MLEAGUE, [0, 323, -323, 0], [0, 323, -323, 0]),
    ],
    ids=_name,
)
def test_pao_of_big_three_dragons(preset, ron, tsumo) -> None:
    state = _win(1, 0, dealer=3, honba=1, melds=DRAGONS)
    assert _ron(state, preset).rewards.tolist() == ron
    assert _tsumo(state, preset).rewards.tolist() == tsumo


@pytest.mark.parametrize(
    "preset, ron",
    [
        (TENHOU, [-160, 323, -163, 0]),  # half each, the honba the liable player's
        (RENMEI, [-163, 323, -160, 0]),  # half each, the honba the discarder's
        (SAIKOUISEN, [-323, 323, 0, 0]),  # no pao: the discarder pays it all
        (KYOUKAI, [-323, 323, 0, 0]),
        (MLEAGUE, [-160, 323, -163, 0]),  # 積み場は鳴かせた者が負担する
    ],
    ids=_name,
)
def test_pao_of_a_ron_dealt_in_by_another_player(preset, ron) -> None:
    state = _replace_state(_win(1, 0, dealer=3, honba=1, melds=DRAGONS), last_player=jnp.int8(0))
    assert _ron(state, preset).rewards.tolist() == ron


def test_the_honba_of_pao_is_a_rule_of_its_own() -> None:
    """Tenhou's pao (the liable player pays the whole win) with 連盟's honba: the discarder's on a ron,
    but in a double yakuman the liable player's on a ron and everyone's on a tsumo."""
    rules = dataclasses.replace(TENHOU, pao_liable_pays_honba=False)
    single = _win(1, 0, dealer=3, honba=1, melds=DRAGONS)
    double = _win(2, 0, dealer=3, honba=1, melds=DRAGONS)
    assert _ron(_replace_state(single, last_player=jnp.int8(0)), rules).rewards.tolist() == [-163, 323, -160, 0]
    assert _ron(_replace_state(double, last_player=jnp.int8(0)), rules).rewards.tolist() == [-320, 643, -323, 0]
    assert _tsumo(single, rules).rewards.tolist() == [0, 323, -323, 0]
    assert _tsumo(double, rules).rewards.tolist() == [-1, 643, -641, -1]


# White a closed kan, Green off P3, then Red, the third dragon, a pon off P2: P2 made it certain.
DRAGONS_AFTER_A_CLOSED_KAN = [(KAN + tile("5z"), "5z", 0), (Action.PON, "6z", 2), (Action.PON, "7z", 1)]
# Red a closed kan, the last of the three: the tile that made it certain was drawn.
DRAGONS_ENDING_IN_A_CLOSED_KAN = [(Action.PON, "5z", 2), (Action.PON, "6z", 1), (KAN + tile("7z"), "7z", 0)]


@pytest.mark.parametrize(
    "preset, liable",
    [(TENHOU, True), (NO_RED, False), (RENMEI, True), (SAIKOUISEN, False), (KYOUKAI, False), (MLEAGUE, True)],
    ids=_name,
)
def test_a_closed_kan_counts_among_the_sets_that_make_pao(preset, liable: bool) -> None:
    """Mリーグ: "大三元→暗槓並びに副露した三元牌二種がある状態の者に、三種類目の三元牌をポン（大明槓）させた場合";
    連盟: "大三元、大四喜、四槓子を確定させる牌を鳴かせた者". P1 tsumos with one honba up; P3 deals."""
    tsumo = _tsumo(_win(1, 0, dealer=3, honba=1, melds=DRAGONS_AFTER_A_CLOSED_KAN), preset)
    assert tsumo.rewards.tolist() == ([0, 323, -323, 0] if liable else [-81, 323, -81, -161])
    nobody = _tsumo(_win(1, 0, dealer=3, honba=1, melds=DRAGONS_ENDING_IN_A_CLOSED_KAN), preset)
    assert nobody.rewards.tolist() == [-81, 323, -81, -161]


@pytest.mark.parametrize(
    "preset, suji",
    [(TENHOU, False), (RENMEI, True), (SAIKOUISEN, False), (KYOUKAI, False), (MLEAGUE, False)],
    ids=_name,
)
def test_kuikae(preset, suji: bool) -> None:
    """P0 discards 3m; P1 chis it with 45m out of 3456m 234p 789s 111z: the 3m may never be
    discarded, the 6m (筋) only where 連盟 allows it."""
    base = default_state()
    state = with_hands(base, {1: "3456m 234p 789s 111z"})
    state = _replace_state(
        state,
        current_player=jnp.int8(1),
        last_player=jnp.int8(0),
        target=jnp.int8(tile("3m")),
        discard_counts=base.players.discard_counts.at[0].set(1),
    )
    mask = _chi(state, jnp.int32(Action.CHI_L), preset).players.legal_action_mask[1]
    assert not bool(mask[tile("3m")])
    assert bool(mask[tile("6m")]) == suji


@pytest.mark.parametrize(
    "preset, offered",
    [
        (TENHOU, [False, False, False, False, True]),  # four tiles left after the draw
        (RENMEI, [False, True, True, True, True]),  # not with the houtei tile
        (SAIKOUISEN, [False, True, True, True, True]),
        (KYOUKAI, [True, True, True, True, True]),  # いつでも
        (MLEAGUE, [False, True, True, True, True]),  # "海底牌を摸した者はリーチを掛ける事はできない"
    ],
    ids=_name,
)
def test_riichi_by_the_tiles_left_in_the_live_wall(preset, offered) -> None:
    state = _init(State, jax.random.PRNGKey(5), preset)
    c_p = int(state.current_player)
    hand = state.players.hand_with_red.at[c_p].set(counts("123456789m 123p 55p"))
    for left, expected in enumerate(offered):
        at = _replace_state(state, next_deck_ix=jnp.int32(int(state.round_state.last_deck_ix) + left))
        mask = _mask_after_draw(at, hand, jnp.int32(c_p), jnp.int8(tile("5p")), preset)
        assert bool(mask[Action.RIICHI]) == expected, left
    poor = _replace_state(state, score=state.round_state.score.at[c_p].set(5))  # 500 points
    assert bool(_mask_after_draw(poor, hand, jnp.int32(c_p), jnp.int8(tile("5p")), preset)[Action.RIICHI]) == (
        preset is not TENHOU
    )


@pytest.mark.parametrize("preset, offered", [(TENHOU, True), (NO_RED, False)] + [(p, False) for p in LEAGUES], ids=_name)
def test_nine_terminals(preset, offered: bool) -> None:
    state = _init(State, jax.random.PRNGKey(0), preset)
    c_p = int(state.current_player)
    hand = state.players.hand_with_red.at[c_p].set(counts("19m 19p 19s 1234z 2345m"))
    assert bool(_mask_after_draw(state, hand, jnp.int32(c_p), jnp.int8(tile("5m")), preset)[Action.KYUUSHU]) == offered


@pytest.mark.parametrize("preset, double_ron", [(TENHOU, True), (NO_RED, False)] + [(p, False) for p in LEAGUES], ids=_name)
def test_double_ron(preset, double_ron: bool) -> None:
    base = default_state()
    mask = base.players.legal_action_mask.at[0, Action.RON].set(True).at[1, Action.RON].set(True)
    state = _replace_state(
        base,
        current_player=jnp.int8(0),
        last_player=jnp.int8(3),
        legal_action_mask=mask,
        fan=base.players.fan.at[:, 0].set(jnp.int32(5)),
        fu=base.players.fu.at[:, 0].set(jnp.int32(30)),
    )
    after = _ron(state, preset)
    # With double ron the second player is asked; with head bump the round is over.
    assert bool(after.round_state.terminated_round) != double_ron


@pytest.mark.parametrize(
    "preset, tenpai",
    [(TENHOU, True), (NO_RED, True), (RENMEI, False), (SAIKOUISEN, False), (KYOUKAI, False), (MLEAGUE, False)],
    ids=_name,
)
def test_a_wait_on_the_fourth_tile_of_ones_own_pon(preset, tenpai: bool) -> None:
    """P1 deals, ponned 7m off P3 and waits on the fourth 7m alone (7m 123p 456p 789s) at an exhaustive
    draw. Tenhou counts the concealed hand only: tenpai. The melds count too, so no tenpai, in
    最高位戦 (第52条6(3): 手牌および自己の副露牌で4枚使われている牌は「任意の1枚」を満たさない), in 協会
    (競技規定 第17条ハ: 自己の手牌および副露牌でアガリ牌を使い切っているものはテンパイとならない), in Mリーグ
    (第3章第11条2), and in 連盟, whose rule book is silent, as at a real table."""
    base = with_hands(default_state(), {1: "7m 123p 456p 789s"})
    state = _replace_state(
        base,
        dealer=jnp.int8(1),
        melds=base.players.melds.at[1, 0].set(Meld.init(Action.PON, tile("7m"), 2)),
        meld_counts=base.players.meld_counts.at[1].set(1),
        has_nagashi_mangan=jnp.zeros(4, dtype=jnp.bool_),
    )
    assert _abortive_draw_normal(state, preset).rewards.tolist() == ([-10, 30, -10, -10] if tenpai else [0, 0, 0, 0])
    assert bool(_will_dealer_continue(state, preset)) == tenpai


@pytest.mark.parametrize("preset, nagashi", [(TENHOU, True), (NO_RED, True)] + [(p, False) for p in LEAGUES], ids=_name)
def test_nagashi_mangan(preset, nagashi: bool) -> None:
    """P0 (the dealer) has a river of terminals and honors only; P1 is tenpai."""
    base = default_state()
    state = _replace_state(
        base,
        dealer=jnp.int8(0),
        can_win=base.players.can_win.at[1, 0].set(True),
        has_nagashi_mangan=jnp.array([True, False, False, False]),
    )
    expected = [120, -40, -40, -40] if nagashi else [-10, 30, -10, -10]
    assert _abortive_draw_normal(state, preset).rewards.tolist() == expected


@pytest.mark.parametrize("preset, fu", [(TENHOU, 50)] + [(p, 40) for p in LEAGUES], ids=_name)
def test_the_pair_of_the_double_wind(preset, fu: int) -> None:
    """East 1, P0 East: 111m 456m 789p 34s 11z and P3 discards 2s. 4 fu for the pair makes 50, 2 makes 40."""
    state = with_hands(default_state(), {0: "111m 456m 789p 34s 11z", 3: "2s 999p 777z 666z 555z 3z"})
    state = _replace_state(state, current_player=jnp.int8(3), next_deck_ix=jnp.int32(60))
    assert int(_discard(state, jnp.int32(tile("2s")), preset).players.fu[0, 0]) == fu


def _end(preset, **overrides):
    state = end_of_round_state(compiled_env(preset), **overrides)
    return _start_next_round_or_end_game(state, jax.random.PRNGKey(0), preset)


def _scores(*values):
    return jnp.array(values, dtype=jnp.int32)


@pytest.mark.parametrize(
    "preset, score, kyotaku, final",
    [
        # 10-30 uma, no oka (30,000 to start and to return); ties share; the sticks left are 供託.
        (SAIKOUISEN, [450, 280, 250, 220], 0, [750, 380, 150, -80]),
        (SAIKOUISEN, [350, 350, 250, 250], 0, [550, 550, 50, 50]),
        (SAIKOUISEN, [400, 300, 260, 220], 2, [700, 400, 160, -80]),
        # +50 +10 -10 -30 from 30,000 with 25,000 to start: the oka is in the first place's 50.
        (KYOUKAI, [400, 260, 190, 150], 0, [900, 360, 90, -150]),
        (KYOUKAI, [300, 300, 200, 200], 0, [600, 600, 0, 0]),
        (KYOUKAI, [350, 250, 200, 180], 2, [850, 350, 100, -120]),
        # Mリーグ: the uma of 協会, but the sticks left go to the top, shared by tied players.
        (MLEAGUE, [400, 260, 190, 150], 0, [900, 360, 90, -150]),
        (MLEAGUE, [350, 250, 200, 180], 2, [870, 350, 100, -120]),
        (MLEAGUE, [350, 350, 200, 90], 1, [655, 655, 100, -210]),
        # No uma on Tenhou unless the env is given order_points; the sticks go to the top.
        (TENHOU, [400, 260, 190, 130], 2, [420, 260, 190, 130]),
    ],
    ids=_name,
)
def test_the_uma(preset, score, kyotaku: int, final) -> None:
    out = _end(preset, score=_scores(*score), kyotaku=jnp.int8(kyotaku))
    assert bool(out.terminated)
    assert out.round_state.score.tolist() == final


@pytest.mark.parametrize(
    "preset, kyotaku, final",
    [
        # The three share the 50,000 of the first three places: 16,600 each, and the 200 left to P1.
        (KYOUKAI, 0, [466, 468, 466, -200]),
        # Mリーグ: the same, and the stick left goes to the three, 400 to P1 and 300 to the others.
        (MLEAGUE, 1, [469, 472, 469, -210]),
    ],
    ids=_name,
)
def test_three_tied_players_leave_the_remainder_to_the_one_nearest_the_first_dealer(preset, kyotaku, final) -> None:
    """Mリーグ: "順位点を分ける" and "起家に近い方が大きいポイントを取得する". P0, P1 and P2 end level at
    30,000; P3 dealt East 1, P1 sat South, P2 West and P0 North."""
    out = _end(
        preset,
        score=_scores(300, 300, 300, 100 - 10 * kyotaku),
        kyotaku=jnp.int8(kyotaku),
        init_wind=jnp.array([3, 1, 2, 0], dtype=jnp.int8),
    )
    assert bool(out.terminated)
    assert out.round_state.score.tolist() == final


@pytest.mark.parametrize("preset, ends", [(TENHOU, True)] + [(p, False) for p in LEAGUES], ids=_name)
def test_a_player_below_zero(preset, ends: bool) -> None:
    out = _end(preset, round=jnp.int8(4), score=_scores(-50, 450, 350, 350))
    assert bool(out.terminated) == ends


@pytest.mark.parametrize("preset, ends", [(TENHOU, True)] + [(p, False) for p in LEAGUES], ids=_name)
def test_the_dealer_wins_south_four_in_the_lead(preset, ends: bool) -> None:
    """アガリやめ: Tenhou's dealer stops there; the leagues' plays on."""
    out = _end(preset, score=_scores(400, 300, 260, 240), has_won=jnp.zeros(4, dtype=jnp.bool_).at[0].set(True))
    assert bool(out.terminated) == ends


@pytest.mark.parametrize("preset, ends", [(TENHOU, False)] + [(p, True) for p in LEAGUES], ids=_name)
def test_nobody_has_30000_when_the_deal_leaves_south_four(preset, ends: bool) -> None:
    """西入: Tenhou goes on into the West round; the leagues end."""
    out = _end(preset, score=_scores(290, 290, 280, 280), kyotaku=jnp.int8(6))
    assert bool(out.terminated) == ends


# Never legal without red fives: the red fives and their calls; without abortive draws: nine terminals.
RED_ACTIONS = [*Tile.RED_FIVE.values(), Action.PON_RED, Action.CHI_L_RED, Action.CHI_M_RED, Action.CHI_R_RED]


@pytest.mark.parametrize("preset", [SAIKOUISEN, KYOUKAI, MLEAGUE], ids=_name)
def test_a_random_game_keeps_the_rules_to_the_end_of_south_four(preset) -> None:
    never_legal = jnp.array([Action.KYUUSHU] + ([] if preset.use_red_fives else RED_ACTIONS))
    env = compiled_env(preset)
    key, sub = jax.random.split(jax.random.PRNGKey(3))
    state = env.init(sub)
    points = int(state.round_state.score.sum())  # 120,000 or 100,000
    oka = sum(preset.uma) // 100  # what the uma adds: 0, or the 20,000 of 協会 and Mリーグ
    rounds = set()
    for _ in range(6000):
        if bool(state.terminated):
            break
        rounds.add(int(state.round_state.round))
        key, action_key, step_key = jax.random.split(key, 3)
        action = jax.random.categorical(action_key, jnp.where(state.legal_action_mask, 0.0, -jnp.inf))
        after = env.step(state, action.astype(jnp.int32), step_key)
        delta = (after.round_state.score - state.round_state.score).astype(jnp.float32)
        assert jnp.allclose(after.rewards, delta)
        assert int(after.round_state.round) <= int(after.round_state.round_limit)  # no 西入
        sticks = 10 * int(after.round_state.kyotaku)
        if bool(after.terminated):
            lost = 0 if preset.leftover_sticks_to_top else sticks  # the sticks left are 供託, or the top's
            assert int(after.round_state.score.sum()) == points + oka - lost
        else:
            assert not bool(after.players.legal_action_mask[:, never_legal].any())
            assert int(after.round_state.score.sum()) + sticks == points
        state = after
    assert bool(state.terminated)
    assert max(rounds) == 7


@pytest.mark.parametrize("preset", [SAIKOUISEN, KYOUKAI, MLEAGUE], ids=_name)
def test_no_cond_in_step_takes_a_lookup_table(preset) -> None:
    """As ``tests/test_vmap_step.py``: vmap would copy the table once per env."""
    from ...test_vmap_step import TABLES, _cond_operand_shapes

    env = Mahjong4p(game_config=preset, round_mode="half", round_end="auto")
    key = jax.random.PRNGKey(0)
    jaxpr = jax.make_jaxpr(env.step)(jax.eval_shape(env.init, key), jnp.int32(0), key)
    shapes = set(_cond_operand_shapes(jaxpr.jaxpr))
    assert not [name for name, table in TABLES.items() if table in shapes]
