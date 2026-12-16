"""Calls and wins on a discard under the rules of the 日本プロ麻雀連盟 (``RENMEI``).

- 喰い替えなし: after a pon or a chi the called tile may not be discarded (現物). The other end
  of a chi's sequence (筋) may be: the rule book forbids only the same tile.
- アガリは上家優先 (head bump): of the players who can ron a discard, the first after the
  discarder wins; nobody else does, and three rons (三家和) do not abort the round.
- 国士無双の暗槓アガリなし: nobody may ron a closed kan, not even on thirteen orphans; an added
  kan can be robbed as usual.
"""

import jax.numpy as jnp

from mahjax.common.action import Action
from mahjax.common.logic import _chi, _discard, _kan, _mask_for_chi, _pass, _pon, _replace_state, _ron
from mahjax.common.meld import Meld
from mahjax.common.tile import Tile
from mahjax.mahjong_4p.config import RENMEI
from mahjax.mahjong_4p.state import default_state

from .helpers import tile, with_hands

KAN = Tile.NUM_TILE_TYPE_WITH_RED


def _called(hands, *, caller: int, discarder: int, called: str):
    base = default_state()
    state = with_hands(base, hands)
    return _replace_state(
        state,
        current_player=jnp.int8(caller),
        last_player=jnp.int8(discarder),
        target=jnp.int8(tile(called)),
        next_deck_ix=jnp.int32(60),
        discard_counts=base.players.discard_counts.at[discarder].set(1),
    )


def test_after_a_chi_only_the_called_tile_may_not_be_discarded() -> None:
    """P0 discards 3m; P1, to its right, chis it with 45m out of 3456m 234p 789s 111z."""
    state = _called({1: "3456m 234p 789s 111z"}, caller=1, discarder=0, called="3m")
    mask = _chi(state, jnp.int32(Action.CHI_L), RENMEI).players.legal_action_mask[1]
    assert not bool(mask[tile("3m")])  # 現物
    assert bool(mask[tile("6m")])  # 筋
    assert bool(mask[tile("2p")])


def test_a_chi_that_leaves_only_the_other_end_to_discard_is_offered() -> None:
    hand = with_hands(default_state(), {1: "4566m", 2: "3345m"}).players.hand_with_red
    # 3m with 45m leaves 66m; 6m with 45m leaves 33m.
    assert bool(_mask_for_chi(default_state(), hand[1], jnp.int8(tile("3m")), RENMEI)[Action.CHI_L])
    assert bool(_mask_for_chi(default_state(), hand[2], jnp.int8(tile("6m")), RENMEI)[Action.CHI_R])


def test_after_a_pon_the_called_tile_may_not_be_discarded() -> None:
    state = _called({1: "555p 234m 789s 11z 23p"}, caller=1, discarder=3, called="5p")
    mask = _pon(state, jnp.int32(Action.PON), RENMEI).players.legal_action_mask[1]
    assert not bool(mask[tile("5p")])
    assert bool(mask[tile("2p")])


def _discards_a_tile_three_can_win_on(waiting=(0, 1, 2)):
    """P3 discards 4p. Of P0, P1 and P2, the ``waiting`` ones are in riichi and wait on it."""
    hands = {
        0: "123m 456m 789m 123p 4p",  # 1p 4p
        1: "123s 456s 789s 11z 56p",  # 4p 7p
        2: "123s 456s 789s 22z 56p",  # 4p 7p
        3: "4p 999m 999p 999s 777z 6z",
    }
    state = with_hands(default_state(), {seat: hands[seat] for seat in (*waiting, 3)})
    riichi = jnp.array([seat in waiting for seat in range(4)])
    state = _replace_state(state, current_player=jnp.int8(3), riichi=riichi, next_deck_ix=jnp.int32(60))
    return _discard(state, jnp.int32(tile("4p")), RENMEI)


def test_the_first_player_after_the_discarder_wins_and_nobody_else() -> None:
    offered = _discards_a_tile_three_can_win_on(waiting=(0, 1))
    assert int(offered.current_player) == 0
    assert bool(offered.legal_action_mask[Action.RON])

    won = _ron(offered, RENMEI)
    assert bool(won.round_state.terminated_round)
    assert won.players.has_won.tolist() == [True, False, False, False]
    assert float(won.rewards[1]) == 0.0


def test_if_the_first_lets_the_win_go_the_next_may_take_it() -> None:
    passed = _pass(_discards_a_tile_three_can_win_on(waiting=(0, 1)), RENMEI)
    assert int(passed.current_player) == 1
    assert bool(passed.legal_action_mask[Action.RON])
    won = _ron(passed, RENMEI)
    assert won.players.has_won.tolist() == [False, True, False, False]


def test_three_rons_on_one_discard_do_not_abort_the_round() -> None:
    won = _ron(_discards_a_tile_three_can_win_on(), RENMEI)
    assert bool(won.round_state.terminated_round)
    assert won.players.has_won.tolist() == [True, False, False, False]
    assert float(won.rewards[0]) > 0
    assert bool(won.players.legal_action_mask[:, Action.DUMMY].all())


def _thirteen_orphans_and_a_kan(*, added: bool):
    """P0 waits on all thirteen orphans. P1 holds the fourth 9s: four in hand (a closed kan), or
    one with a pon of 9s off P2 (an added kan)."""
    hands = {0: "19m 19p 19s 1234567z"}
    hands[1] = "9s 123m 456m 789p 1z" if added else "9999s 123m 456m 789p 1z"
    state = with_hands(default_state(), hands)
    if added:
        state = _replace_state(
            state,
            melds=state.players.melds.at[1, 0].set(Meld.init(Action.PON, tile("9s"), 1)),
            meld_counts=state.players.meld_counts.at[1].set(1),
            pon=state.players.pon.at[1, tile("9s")].set(jnp.int32(1 << 2 | 0)),
            is_hand_concealed=state.players.is_hand_concealed.at[1].set(False),
        )
    state = _replace_state(state, current_player=jnp.int8(1), next_deck_ix=jnp.int32(60))
    assert bool(state.players.can_win[0, tile("9s")])
    return _kan(state, jnp.int32(KAN + tile("9s")), RENMEI)


def test_thirteen_orphans_cannot_rob_a_closed_kan() -> None:
    out = _thirteen_orphans_and_a_kan(added=False)
    assert not bool(out.players.legal_action_mask[0, Action.RON])
    assert int(out.current_player) == 1
    assert bool(out.round_state.kan_declared)


def test_thirteen_orphans_can_rob_an_added_kan() -> None:
    out = _thirteen_orphans_and_a_kan(added=True)
    assert int(out.current_player) == 0
    assert bool(out.legal_action_mask[Action.RON])
