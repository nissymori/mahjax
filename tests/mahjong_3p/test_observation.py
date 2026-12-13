"""The 3-player observation's ``tiles_seen`` must count the norths set aside
via kita: they sit face-up on the table and each is a dora, so they are visible
from every seat.

The states are built directly from ``default_state()`` with ``dataclasses.replace``
-- no env rollout is needed, since ``_observe`` reads the state fields as they
stand.
"""

import dataclasses

import jax.numpy as jnp
import numpy as np

from mahjax.mahjong_3p import observation
from mahjax.mahjong_3p.constants import NORTH
from mahjax.mahjong_3p.state import default_state


def _state_with(kita, observer_hand_norths=0):
    """A default state whose players carry the given kita counts and whose
    observer (seat 0, the default current player) holds the given norths."""
    state = default_state()
    hand = state.players.hand.at[0, NORTH].set(observer_hand_norths)
    players = dataclasses.replace(
        state.players,
        hand=hand,
        kita=jnp.asarray(kita, dtype=jnp.int8),
    )
    return dataclasses.replace(state, players=players)


def test_tiles_seen_counts_kita_norths():
    obs = observation._observe(_state_with([2, 1, 0]))
    assert int(obs["tiles_seen"][NORTH]) == 3


def test_tiles_seen_without_kita_is_unchanged():
    obs = observation._observe(_state_with([0, 0, 0]))
    assert int(obs["tiles_seen"][NORTH]) == 0


def test_tiles_seen_kita_adds_to_hand_norths():
    # A kita'd north leaves the hand, but a north still held concealed is visible
    # to its holder too: the two sources must add, not overwrite.
    obs = observation._observe(_state_with([1, 0, 0], observer_hand_norths=1))
    assert int(obs["tiles_seen"][NORTH]) == 2


def test_tiles_seen_kita_leaves_other_bins_alone():
    base = observation._observe(_state_with([0, 0, 0]))
    obs = observation._observe(_state_with([1, 1, 1]))
    others = [t for t in range(34) if t != NORTH]
    np.testing.assert_array_equal(
        np.asarray(obs["tiles_seen"])[others],
        np.asarray(base["tiles_seen"])[others],
    )
    assert int(obs["tiles_seen"][NORTH]) == 3


def test_observe_privileged_shares_the_corrected_tiles_seen():
    obs = observation._observe_privileged(_state_with([2, 1, 0]))
    assert int(obs["tiles_seen"][NORTH]) == 3
