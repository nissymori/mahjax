import jax
import jax.numpy as jnp
import numpy as np

from mahjax.common.action import Action
from mahjax.common.hand import THIRTEEN_ORPHAN_IDX, Hand
from mahjax.common.tile import Tile


def test_red_pon_consumes_red_five_first() -> None:
    hand = jnp.zeros((Tile.NUM_TILE_TYPE_WITH_RED,), dtype=jnp.int8)
    hand = hand.at[Tile.BLACK_FIVE["m"]].set(2)
    hand = hand.at[Tile.RED_FIVE["m"]].set(1)
    hand = hand.at[3].set(1)  # 4m
    hand = hand.at[5].set(1)  # 6m

    assert bool(Hand.can_red_pon(hand, Tile.BLACK_FIVE["m"]))
    after_pon = Hand.pon(hand, Tile.BLACK_FIVE["m"], Action.PON_RED)
    assert int(after_pon[Tile.BLACK_FIVE["m"]]) == 1
    assert int(after_pon[Tile.RED_FIVE["m"]]) == 0

def test_open_closed_added_kan_for_red_five_family() -> None:
    hand_open = jnp.zeros((Tile.NUM_TILE_TYPE_WITH_RED,), dtype=jnp.int8)
    hand_open = hand_open.at[Tile.BLACK_FIVE["p"]].set(3)
    hand_open = hand_open.at[Tile.RED_FIVE["p"]].set(1)
    assert bool(Hand.can_open_kan(hand_open, Tile.BLACK_FIVE["p"]))
    open_after = Hand.open_kan(hand_open, Tile.BLACK_FIVE["p"])
    assert int(open_after.sum()) == int(hand_open.sum()) - 3

    hand_closed = jnp.zeros((Tile.NUM_TILE_TYPE_WITH_RED,), dtype=jnp.int8)
    hand_closed = hand_closed.at[Tile.BLACK_FIVE["s"]].set(3)
    hand_closed = hand_closed.at[Tile.RED_FIVE["s"]].set(1)
    assert bool(Hand.can_closed_kan(hand_closed, Tile.BLACK_FIVE["s"]))
    closed_after = Hand.closed_kan(hand_closed, Tile.BLACK_FIVE["s"])
    assert int(closed_after.sum()) == int(hand_closed.sum()) - 4

    hand_added = jnp.zeros((Tile.NUM_TILE_TYPE_WITH_RED,), dtype=jnp.int8)
    hand_added = hand_added.at[Tile.BLACK_FIVE["m"]].set(1)
    added_after = Hand.added_kan(hand_added, Tile.BLACK_FIVE["m"])
    assert int(added_after[Tile.BLACK_FIVE["m"]]) == 0


def test_four_black_fives_make_a_closed_kan_without_red_fives() -> None:
    """A wall without red fives deals four black fives: the closed kan takes the four of them."""
    for suit in "mps":
        five = Tile.BLACK_FIVE[suit]
        hand = jnp.zeros((Tile.NUM_TILE_TYPE_WITH_RED,), dtype=jnp.int8).at[five].set(4).at[0].set(1)
        assert bool(Hand.can_closed_kan(hand, five))
        after = Hand.closed_kan(hand, five)
        assert int(after[five]) == 0 and int(after[Tile.RED_FIVE[suit]]) == 0
        assert int(after.sum()) == int(hand.sum()) - 4
        # Three black fives and no red one are a pon, not a kan.
        assert not bool(Hand.can_closed_kan(hand.at[five].set(3), five))


def test_no_red_offers_the_closed_kan_of_four_black_fives() -> None:
    from mahjax.common.logic import _mask_after_draw, _replace_state
    from mahjax.mahjong_4p.config import NO_RED
    from mahjax.mahjong_4p.state import default_state

    hand = jnp.zeros((Tile.NUM_TILE_TYPE_WITH_RED,), dtype=jnp.int8)
    for tile in [13, 13, 13, 13, 0, 1, 2, 3, 4, 5, 24, 25, 26, 27]:  # 5555p 123m 456m 789s E
        hand = hand.at[tile].add(1)
    state = _replace_state(default_state(), current_player=jnp.int8(0), next_deck_ix=jnp.int32(60))
    mask = _mask_after_draw(state, state.players.hand_with_red.at[0].set(hand), jnp.int32(0), jnp.int8(27), NO_RED)
    assert bool(mask[Tile.NUM_TILE_TYPE_WITH_RED + 13])


def test_can_ron_is_false_on_a_fifth_copy() -> None:
    """66 7777 99m EEE CC holds every 7m; a fifth one would carry into 6m and read 666 99m EEE CC."""
    hand = jnp.zeros((Tile.NUM_TILE_TYPE_WITH_RED,), dtype=jnp.int8)
    hand = hand.at[5].set(2).at[6].set(4).at[8].set(2).at[27].set(3).at[33].set(2)
    for h in (hand, Hand.to_34(hand)):
        assert not bool(jax.vmap(Hand.can_ron, in_axes=(None, 0))(h, jnp.arange(Tile.NUM_TILE_TYPE)).any())

    # A red five counts toward the four: 44 5550 77m EEE CC.
    hand = jnp.zeros((Tile.NUM_TILE_TYPE_WITH_RED,), dtype=jnp.int8)
    hand = hand.at[3].set(2).at[4].set(3).at[Tile.RED_FIVE["m"]].set(1).at[6].set(2).at[27].set(3).at[33].set(2)
    assert not bool(Hand.can_ron(hand, Tile.BLACK_FIVE["m"]))
    assert not bool(Hand.can_ron(hand, Tile.RED_FIVE["m"]))
    assert not bool(Hand.can_ron(Hand.to_34(hand), Tile.BLACK_FIVE["m"]))

    # Melded copies are not in the hand: a 7m single wait next to a pon of 7m still counts, as on Tenhou.
    hand = jnp.zeros((Tile.NUM_TILE_TYPE_WITH_RED,), dtype=jnp.int8).at[6].set(1).at[9:18].set(1)  # 7m 123456789p
    assert bool(Hand.can_ron(hand, 6))


def test_can_ron_never_waits_on_a_tile_held_four_times() -> None:
    """Every one-suit shape with a quad, padded to 13 tiles with honor pons and a pair."""
    shapes = np.stack(np.meshgrid(*[np.arange(5, dtype=np.int8)] * 9, indexing="ij"), axis=-1).reshape(-1, 9)
    n = shapes.sum(axis=1)
    shapes = shapes[(shapes == 4).any(axis=1) & (n % 3 != 0) & (n <= 13)]
    n = shapes.sum(axis=1)
    hands = np.zeros((len(shapes), Tile.NUM_TILE_TYPE), dtype=np.int8)
    hands[:, :9] = shapes
    hands[:, 27:31] = 3 * (np.arange(4) < ((13 - n) // 3)[:, None])  # EEE SSS WWW NNN
    hands[:, 33] = 2 * (n % 3 == 2)  # CC
    assert (hands.sum(axis=1) == 13).all()

    can_win = jax.jit(jax.vmap(jax.vmap(Hand.can_ron, in_axes=(None, 0)), in_axes=(0, None)))(
        jnp.asarray(hands), jnp.arange(9)
    )

    assert not bool((can_win & (hands[:, :9] == 4)).any())


def test_discard_waits_matches_can_ron() -> None:
    tiles = jnp.arange(Tile.NUM_TILE_TYPE)
    empty = jnp.zeros(Tile.NUM_TILE_TYPE, dtype=jnp.int8)
    hands = jnp.stack([
        empty,
        jnp.bincount(jnp.array([0, 1, 4, 6, 9, 10, 11, 15, 18, 20, 22, 27, 30, 32]), length=34),
        jnp.bincount(jnp.array([0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 27]), length=34),
        empty.at[::4].set(2).at[24:].set(0).at[33].set(2),
        empty.at[THIRTEEN_ORPHAN_IDX].set(1).at[4].set(1),
        empty.at[5].set(2).at[6].set(4).at[8].set(2).at[27].set(3).at[33].set(2),
        jnp.full_like(empty, 4),  # Some fifth-copy suit codes would exceed the cache range.
    ]).astype(jnp.int8)
    candidates = jnp.maximum(hands[:, None, :] - jnp.eye(34, dtype=hands.dtype), 0)
    ron_for_each_tile = jax.vmap(Hand.can_ron, in_axes=(None, 0))
    expected = jax.jit(jax.vmap(jax.vmap(ron_for_each_tile, in_axes=(0, None)), in_axes=(0, None)))(
        candidates, tiles
    )
    actual = jax.jit(jax.vmap(Hand.discard_waits))(hands)

    assert actual.shape == (len(hands), 34, 34)
    assert actual.dtype == jnp.bool_
    assert jnp.array_equal(actual, expected)


def test_riichi_discards_match_tenpai_after_discard() -> None:
    orphans = jnp.zeros(37, dtype=jnp.int8).at[THIRTEEN_ORPHAN_IDX].set(1)
    red = Tile.RED_FIVE["m"]
    black = Tile.BLACK_FIVE["m"]
    red_only = orphans.at[red].set(1)
    mixed_fives = jnp.zeros_like(orphans).at[3].set(2).at[black].set(3).at[red].set(1)
    mixed_fives = mixed_fives.at[6].set(2).at[27].set(3).at[33].set(3)
    hands = jnp.stack([jnp.zeros_like(orphans), red_only, mixed_fives])

    def reference(hand):
        return jax.vmap(lambda i: (hand[i] != 0) & Hand.is_tenpai(Hand.sub(hand, i)))(
            jnp.arange(hand.shape[0])
        )

    for batch in (hands, jax.vmap(Hand.to_34)(hands)):
        expected = jax.jit(jax.vmap(reference))(batch)
        assert jnp.array_equal(jax.jit(jax.vmap(Hand.riichi_discard_mask))(batch), expected)
        assert jnp.array_equal(jax.jit(jax.vmap(Hand.can_riichi))(batch), expected.any(axis=1))

    assert jnp.array_equal(Hand.riichi_discard_mask(red_only), jnp.arange(37) == red)
    assert jnp.array_equal(Hand.discard_waits(red_only), Hand.discard_waits(Hand.to_34(red_only)))


def test_red_call_logic_matches_expected_reference_cases() -> None:
    hand = jnp.zeros((37,), dtype=jnp.int8)
    hand = hand.at[Tile.BLACK_FIVE['p']].set(2)
    hand = hand.at[Tile.RED_FIVE['p']].set(1)
    hand = hand.at[12].set(1)  # 4p

    assert bool(Hand.can_red_pon(hand, Tile.BLACK_FIVE['p']))
    assert bool(Hand.can_open_kan(hand, Tile.BLACK_FIVE['p']))
    assert bool(Hand.can_open_kan(hand, Tile.RED_FIVE['p']))
    assert bool(Hand.can_chi(hand, 14, Action.CHI_R_RED))

    pon_hand = Hand.pon(hand, Tile.BLACK_FIVE['p'], Action.PON_RED)
    assert int(pon_hand[Tile.BLACK_FIVE['p']]) == 1
    assert int(pon_hand[Tile.RED_FIVE['p']]) == 0

    chi_hand = Hand.chi(hand, 14, Action.CHI_R_RED)
    assert int(chi_hand[12]) == 0
    assert int(chi_hand[Tile.RED_FIVE['p']]) == 0
    assert int(chi_hand[14]) == 0

    open_kan_black_target = Hand.open_kan(hand, Tile.BLACK_FIVE['p'])
    assert int(open_kan_black_target[Tile.BLACK_FIVE['p']]) == 0
    assert int(open_kan_black_target[Tile.RED_FIVE['p']]) == 0

    hand_red_target = jnp.zeros((37,), dtype=jnp.int8).at[Tile.BLACK_FIVE['m']].set(3)
    open_kan_red_target = Hand.open_kan(hand_red_target, Tile.RED_FIVE['m'])
    assert int(open_kan_red_target[Tile.BLACK_FIVE['m']]) == 0

    closed_kan_hand = jnp.zeros((37,), dtype=jnp.int8)
    closed_kan_hand = closed_kan_hand.at[Tile.BLACK_FIVE['s']].set(3)
    closed_kan_hand = closed_kan_hand.at[Tile.RED_FIVE['s']].set(1)
    after_closed_kan = Hand.closed_kan(closed_kan_hand, Tile.BLACK_FIVE['s'])
    assert int(after_closed_kan[Tile.BLACK_FIVE['s']]) == 0
    assert int(after_closed_kan[Tile.RED_FIVE['s']]) == 0
