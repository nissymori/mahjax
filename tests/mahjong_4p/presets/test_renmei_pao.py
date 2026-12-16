"""Pao (役満のパオ) under the rules of the 日本プロ麻雀連盟 (``RENMEI``): the player whose discard was
called for the set that made 大三元, 大四喜 or 四槓子 certain is liable.

- A tsumo is the liable player's alone; a ron is split half and half with the discarder.
- The honba (積み場) is the discarder's on a ron and the liable player's on a tsumo; in a double
  yakuman the honba of a tsumo is paid by all three and that of a ron by the liable player.
- In a double yakuman the liability covers only its own yakuman; the other is paid as usual.
- 四槓子: the liable player is the one whose discard made the fourth kan, an open kan. An added
  kan's fourth tile was drawn, so it makes nobody liable.

P0 wins and P3 deals in every test; one honba is on the table unless a test says otherwise.
"""

import jax
import jax.numpy as jnp

from mahjax.common.action import Action
from mahjax.common.logic import _replace_state, _ron, _step, _tsumo
from mahjax.common.meld import Meld
from mahjax.common.tile import Tile
from mahjax.mahjong_4p.config import RENMEI
from mahjax.mahjong_4p.state import default_state

from .helpers import STEP_KEY, tile, with_hands

KAN = Tile.NUM_TILE_TYPE_WITH_RED  # a closed or added kan of tile type t is KAN + t
# A whole step (the kan, then the replacement tile), which records the kan in the round's history.
step = jax.jit(_step, static_argnames=("game_config", "round_end"))


def _won(melds, *, yakuman: int, discarder: int = 1, dealer: int = 3, honba: int = 1):
    """P0 holds the open sets ``melds`` ((action, tile, src) in call order) and wins a ``yakuman``-fold yakuman."""
    base = default_state()
    slots = base.players.melds
    for i, (action, tile_text, src) in enumerate(melds):
        slots = slots.at[0, i].set(Meld.init(action, tile(tile_text), src))
    return _replace_state(
        base,
        current_player=jnp.int8(0),
        last_player=jnp.int8(discarder),
        dealer=jnp.int8(dealer),
        honba=jnp.int32(honba),
        next_deck_ix=jnp.int32(50),
        melds=slots,
        meld_counts=base.players.meld_counts.at[0].set(len(melds)),
        is_hand_concealed=base.players.is_hand_concealed.at[0].set(False),
        fan=base.players.fan.at[0, 0].set(jnp.int32(yakuman)),
        fu=base.players.fu.at[0, 0].set(jnp.int32(0)),  # fu 0: a yakuman
    )


# White from P1, Green from P3, then Red, the third dragon, as an open kan off P2: P2 is liable.
DRAGONS = [(Action.PON, "5z", 1), (Action.PON, "6z", 3), (Action.OPEN_KAN, "7z", 2)]
# East, South, West from P1, P2, P3, then North, the fourth wind, from P1: P1 is liable.
WINDS = [(Action.PON, "1z", 1), (Action.PON, "2z", 2), (Action.PON, "3z", 3), (Action.PON, "4z", 1)]


def test_a_yakuman_ron_is_split_with_the_liable_player_and_the_discarder_pays_the_honba() -> None:
    # 32,000: 16,000 each from P1 (the discarder) and P2 (liable), and the honba from P1.
    assert _ron(_won(DRAGONS, yakuman=1), RENMEI).rewards.tolist() == [323, -163, -160, 0]


def test_a_yakuman_tsumo_is_the_liable_players_alone_honba_included() -> None:
    assert _tsumo(_won(DRAGONS, yakuman=1), RENMEI).rewards.tolist() == [323, 0, -323, 0]


def test_the_liable_player_who_deals_in_pays_it_all() -> None:
    assert _ron(_won(DRAGONS, yakuman=1, discarder=2), RENMEI).rewards.tolist() == [323, 0, -323, 0]


def test_a_dealers_yakuman_ron_is_split_evenly() -> None:
    # 48,000: 24,000 each, and the honba from the discarder.
    assert _ron(_won(DRAGONS, yakuman=1, dealer=0), RENMEI).rewards.tolist() == [483, -243, -240, 0]


def test_in_a_double_yakuman_ron_only_the_pao_yakuman_is_split_and_the_liable_player_pays_the_honba() -> None:
    # Big three dragons + all honors, 64,000: the dragons' 32,000 split, the other 32,000 the
    # discarder's; the honba from P2 (liable).
    assert _ron(_won(DRAGONS, yakuman=2), RENMEI).rewards.tolist() == [643, -480, -163, 0]


def test_in_a_double_yakuman_tsumo_the_liable_player_pays_one_yakuman_and_all_three_the_rest() -> None:
    # The dragons' 32,000 from P2; the other yakuman as a tsumo (8,000 / 16,000), and 100 a honba
    # from each of the three.
    assert _tsumo(_won(DRAGONS, yakuman=2), RENMEI).rewards.tolist() == [643, -81, -401, -161]


def test_big_four_winds_makes_the_discarder_of_the_fourth_wind_liable() -> None:
    assert _tsumo(_won(WINDS, yakuman=1), RENMEI).rewards.tolist() == [323, -323, 0, 0]
    assert _ron(_won(WINDS, yakuman=1, discarder=3), RENMEI).rewards.tolist() == [323, -160, 0, -163]


def _three_kans(hand: str, *, pon_9p_from=None):
    """P0 (P2 deals) has closed kans of 1m, 9m and 1p, and maybe a pon of 9p, and holds ``hand``."""
    base = default_state()
    melds = base.players.melds
    for slot, kanned in enumerate(("1m", "9m", "1p")):
        melds = melds.at[0, slot].set(Meld.init(KAN + tile(kanned), tile(kanned), 0))
    n_melds, pon = 3, base.players.pon
    if pon_9p_from is not None:
        melds = melds.at[0, 3].set(Meld.init(Action.PON, tile("9p"), pon_9p_from))
        pon = pon.at[0, tile("9p")].set(jnp.int32(pon_9p_from << 2 | 3))
        n_melds = 4
    state = with_hands(base, {0: hand})
    return _replace_state(
        state,
        current_player=jnp.int8(0),
        dealer=jnp.int8(2),
        next_deck_ix=jnp.int32(60),
        last_deck_ix=jnp.int8(14 + 3),  # the three kans moved the haitei line
        n_kan=base.players.n_kan.at[0].set(3),
        n_kan_doras=jnp.int8(3),
        melds=melds,
        meld_counts=base.players.meld_counts.at[0].set(n_melds),
        pon=pon,
        is_hand_concealed=base.players.is_hand_concealed.at[0].set(pon_9p_from is None),
        dora_indicators=jnp.full(5, -1, dtype=jnp.int8),
    )


def _fourth_kan_by_open_kan(rinshan: str, *, honba: int = 0, game_config=RENMEI):
    """P1 discards 9p and P0 makes its fourth kan, an open kan with 999p, then draws ``rinshan``."""
    state = _three_kans("999p 1z")
    state = _replace_state(
        state,
        last_player=jnp.int8(1),
        target=jnp.int8(tile("9p")),
        honba=jnp.int32(honba),
        discard_counts=state.players.discard_counts.at[1].set(1),
        deck=state.round_state.deck.at[10 + 3].set(jnp.int8(tile(rinshan))),  # the fourth replacement tile
    )
    return step(state, jnp.int32(Action.OPEN_KAN), STEP_KEY, game_config=game_config)


def test_the_discarder_of_the_fourth_kans_tile_is_liable_for_four_kans() -> None:
    drawn = _fourth_kan_by_open_kan("1z")  # the 1z single wait: a rinshan tsumo
    assert int(drawn.players.n_kan[0]) == 4
    assert bool(drawn.players.legal_action_mask[0, Action.TSUMO])
    assert (int(drawn.players.fan[0, 0]), int(drawn.players.fu[0, 0])) == (1, 0)  # four kans
    assert _tsumo(drawn, RENMEI).rewards.tolist() == [320, -320, 0, 0]


def test_the_four_kans_liability_splits_a_later_ron() -> None:
    drawn = _fourth_kan_by_open_kan("2z", honba=1)  # no win: P0 goes on waiting on 1z
    assert not bool(drawn.players.legal_action_mask[0, Action.TSUMO])
    # P3 discards 1z and P0 wins on it: P1 (liable) and P3 pay 16,000 each, P3 the honba.
    ron = _replace_state(
        drawn,
        current_player=jnp.int8(0),
        last_player=jnp.int8(3),
        target=jnp.int8(tile("1z")),
        fan=drawn.players.fan.at[0, 0].set(jnp.int32(1)),
        fu=drawn.players.fu.at[0, 0].set(jnp.int32(0)),
    )
    assert _ron(ron, RENMEI).rewards.tolist() == [323, -160, 0, -163]


def test_an_added_kan_as_the_fourth_kan_makes_nobody_liable() -> None:
    """P0 ponned 9p off P1 and draws the fourth 9p: the added kan's tile was drawn, not called."""
    state = _three_kans("9p 1z", pon_9p_from=1)
    state = _replace_state(
        state,
        last_draw=jnp.int8(tile("9p")),
        deck=state.round_state.deck.at[10 + 3].set(jnp.int8(tile("1z"))),
    )
    drawn = step(state, jnp.int32(KAN + tile("9p")), STEP_KEY, game_config=RENMEI)
    assert int(drawn.players.n_kan[0]) == 4
    assert (int(drawn.players.fan[0, 0]), int(drawn.players.fu[0, 0])) == (1, 0)
    # An ordinary non-dealer yakuman tsumo: 8,000 / 16,000.
    assert _tsumo(drawn, RENMEI).rewards.tolist() == [320, -80, -160, -80]
