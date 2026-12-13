"""``observe`` on the state that ``auto_reset`` returns at the end of a game.

It is the first state of the next game, with the ``terminated`` of the game that ended: the caller
reads it as ``done``. The observation is about the new game, in which the dealer is to discard.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mahjax
from mahjax.wrappers.auto_reset_wrapper import auto_reset


def _end_the_game(state, action, key):
    return state.replace(terminated=jnp.bool_(True))


@pytest.mark.parametrize("env_name", ["red_4p", "red_3p", "transparent_4p"])
def test_the_first_observation_after_auto_reset_is_that_of_a_new_game(env_name):
    env = mahjax.make(env_name)
    observe = jax.jit(env.observe)
    key = jax.random.PRNGKey(0)
    state = jax.jit(auto_reset(_end_the_game, env.init))(env.init(key), 0, key)
    assert bool(state.terminated)

    obs = observe(state)
    assert bool(obs["is_discard_node"])
    assert int(obs["last_draw"]) == int(state.round_state.last_draw) >= 0
    expected = observe(state.replace(terminated=jnp.bool_(False)))
    for name, value in expected.items():
        np.testing.assert_array_equal(np.asarray(obs[name]), np.asarray(value), err_msg=name)
