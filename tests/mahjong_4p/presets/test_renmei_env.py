"""The rules of the 日本プロ麻雀連盟 (``RENMEI``) as an env: the deal, and whole games of
random and rule-based play that keep the rules' invariants."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest

import mahjax
from mahjax.common.action import Action
from mahjax.common.tile import Tile
from mahjax.mahjong_4p.config import RENMEI
from mahjax.mahjong_4p.env import Mahjong4p

from ...test_vmap_step import TABLES, _cond_operand_shapes
from .helpers import compiled_env

# Never legal under these rules: the red fives and their calls (赤なし), and nine terminals (途中流局なし).
NEVER_LEGAL = jnp.array(
    [*Tile.RED_FIVE.values(), Action.PON_RED, Action.CHI_L_RED, Action.CHI_M_RED, Action.CHI_R_RED, Action.KYUUSHU]
)


def test_the_4p_game_takes_the_renmei_rules() -> None:
    env = Mahjong4p(game_config=RENMEI)
    assert env.game_config is RENMEI
    assert env.num_players == 4
    assert env.num_actions == Action.NUM_ACTION
    assert Mahjong4p(game_config=RENMEI, round_mode="half").round_limit == 7  # 東南戦
    assert Mahjong4p(game_config=RENMEI, round_mode="east").round_limit == 3
    # The preset changed is a config of its own.
    assert Mahjong4p(game_config=dataclasses.replace(RENMEI, enable_ippatsu=True)).game_config.enable_ippatsu


def test_the_preset_is_the_rule_book() -> None:
    assert not RENMEI.use_red_fives
    assert not RENMEI.allow_double_ron  # アガリは上家優先
    assert not RENMEI.enable_special_abortive_draw  # 途中流局なし
    assert RENMEI.enable_pao  # 大三元・大四喜・四槓子
    assert not RENMEI.enable_ippatsu  # 一発、裏ドラ、槓ドラなし
    assert not RENMEI.enable_ura_dora
    assert not RENMEI.enable_kan_dora


def test_the_uma_is_the_rules_own() -> None:
    """The 順位点 follow from how many players are 浮き, so a fixed ``order_points`` has no place."""
    with pytest.raises(ValueError, match="order_points"):
        Mahjong4p(game_config=RENMEI, order_points=[300, 100, -100, -300])
    with pytest.raises(ValueError, match="order_points"):
        Mahjong4p(game_config=RENMEI, order_points=[0, 0, 0, 0])


def test_everyone_starts_with_30000_and_only_the_first_indicator_is_up() -> None:
    env = compiled_env(RENMEI)
    for seed in range(3):
        state = env.init(jax.random.PRNGKey(seed))
        assert state.round_state.score.tolist() == [300, 300, 300, 300]
        assert int(state.round_state.deck.max()) < Tile.NUM_TILE_TYPE  # no red five in the wall
        assert int(state.round_state.dora_indicators[0]) >= 0
        assert bool((state.round_state.dora_indicators[1:] == -1).all())
        assert bool((state.round_state.ura_dora_indicators == -1).all())  # no ura dora
        assert not bool(state.legal_action_mask[NEVER_LEGAL].any())


def _check_step(before, after) -> None:
    """What every step of a game under the RENMEI rules keeps."""
    if not bool(after.terminated):  # a terminal state makes every action legal (``MahjongEnv.step``)
        assert not bool(after.legal_action_mask[NEVER_LEGAL].any())
        assert not bool(after.players.legal_action_mask[:, NEVER_LEGAL].any())
    assert not bool(after.players.ippatsu.any())  # 一発なし
    assert bool((after.round_state.ura_dora_indicators == -1).all())  # 裏ドラなし
    assert bool((after.round_state.dora_indicators[1:] == -1).all())  # 槓ドラなし
    assert int(after.round_state.round) <= int(after.round_state.round_limit)  # no 西入
    # The rewards are the step's score movement, the 順位点 included at the end.
    delta = (after.round_state.score - before.round_state.score).astype(jnp.float32)
    assert jnp.allclose(after.rewards, delta), (after.rewards, delta)
    sticks = 10 * int(after.round_state.kyotaku)
    if bool(after.terminated):
        # The riichi sticks left on the table at the end are 供託: nobody gets them.
        assert int(after.round_state.score.sum()) == 1200 - sticks
    else:
        assert int(after.round_state.score.sum()) + sticks == 1200


def _play(env, act, seed: int, max_steps: int):
    key = jax.random.PRNGKey(seed)
    key, sub = jax.random.split(key)
    state = env.init(sub)
    rounds = set()
    for _ in range(max_steps):
        if bool(state.terminated):
            break
        rounds.add(int(state.round_state.round))
        key, action_key, step_key = jax.random.split(key, 3)
        after = env.step(state, act(state, action_key), step_key)
        _check_step(state, after)
        state = after
    return state, rounds


def _random_action(state, key):
    return jax.random.categorical(key, jnp.where(state.legal_action_mask, 0.0, -jnp.inf)).astype(jnp.int32)


def test_a_random_game_plays_to_the_end_of_south_four() -> None:
    state, rounds = _play(compiled_env(RENMEI), _random_action, seed=0, max_steps=6000)
    assert bool(state.terminated)
    assert max(rounds) == 7  # it ends after South 4, never before nor in a 西入


def test_a_random_game_with_the_round_end_confirmed_by_dummy_actions() -> None:
    state, rounds = _play(compiled_env(RENMEI, round_mode="east", round_end="confirm"), _random_action, seed=1, max_steps=6000)
    assert bool(state.terminated)
    assert max(rounds) == 3


def test_the_rule_based_player_plays_a_whole_game() -> None:
    act = jax.jit(mahjax.rule_based_player)
    state, _ = _play(compiled_env(RENMEI), lambda s, k: act(s, k).astype(jnp.int32), seed=2, max_steps=6000)
    assert bool(state.terminated)


@pytest.mark.parametrize("round_end", ["auto", "confirm"])
def test_no_cond_in_step_takes_a_lookup_table(round_end: str) -> None:
    """As ``tests/test_vmap_step.py``: vmap would copy the table once per env."""
    env = Mahjong4p(game_config=RENMEI, round_mode="half", round_end=round_end)
    key = jax.random.PRNGKey(0)
    state = jax.eval_shape(env.init, key)
    jaxpr = jax.make_jaxpr(env.step)(state, jnp.int32(0), key)
    shapes = set(_cond_operand_shapes(jaxpr.jaxpr))
    taken = sorted(name for name, table in TABLES.items() if table in shapes)
    assert not taken, f"a cond in env.step takes the {', '.join(taken)} table, which vmap copies once per env"
