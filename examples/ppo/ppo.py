"""Train a mahjong agent from scratch with PPO. One network plays all four seats.

    python ppo.py                                     # riichi mahjong with red fives (Tenhou rules)
    python ppo.py "order_points=[450,50,-150,-350]"   # other points for the final places
"""

import time
from functools import partial
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import serialization
from flax.training.train_state import TrainState
from omegaconf import OmegaConf
from pydantic import BaseModel

import mahjax
from mahjax.wrappers.auto_reset_wrapper import auto_reset

from feature import features
from network import ActorCritic


class Config(BaseModel, extra="forbid"):
    # Rules
    env: Literal["red_4p", "no_red_4p"] = "red_4p"  # no_red_4p: without red fives
    round_mode: Literal["half", "east", "single"] = "half"  # East-South games, East games or single rounds
    order_points: list[int] = [350, 50, -150, -250]  # for 1st to 4th place, in hundreds of points
    # Data of one update, on all GPUs together
    num_envs: int = 8192
    num_steps: int = 256
    minibatch_size: int = 8192
    # The learning rate and the entropy bonus change once, after update `switch_at`
    num_updates: int = 6000
    switch_at: int = 5000
    lr: float = 2e-4
    lr_final: float = 2e-5
    ent_coef: float = 0.05
    ent_coef_final: float = 0.01
    # PPO
    clip_eps: float = 0.2
    gae_lambda: float = 0.5  # for the advantages
    value_lambda: float = 0.8  # for the targets of the value
    value_coef: float = 0.5
    # Run
    seed: int = 0
    log_interval: int = 10
    save_interval: int = 500


cfg = Config(**OmegaConf.to_object(OmegaConf.from_cli()))
env = mahjax.make(cfg.env, round_mode=cfg.round_mode, order_points=cfg.order_points)
env_step = auto_reset(env.step, env.init)  # starts a new game when one ends
network = ActorCritic(env.num_actions)

NUM_GPUS = jax.local_device_count()
NUM_ENVS = cfg.num_envs // NUM_GPUS  # on each GPU
NUM_MINIBATCHES = cfg.num_envs * cfg.num_steps // cfg.minibatch_size
REWARD_SCALE = 320  # MahJax counts in hundreds of points: 1.0 is 32,000 points
BINS = jnp.linspace(-3, 3, network.num_bins)  # the value head is a distribution over these values


class Transition(NamedTuple):
    obs: dict  # from MahJax. features(obs) is 60 times larger, so we make it just before the network
    legal: jax.Array  # the legal actions
    player: jax.Array
    action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array  # of all four players
    done: jax.Array  # the game ended


def log_policy(logits, legal):
    return jax.nn.log_softmax(jnp.where(legal, logits, -1e9))


def select(x, action):
    return jnp.take_along_axis(x, action[:, None], axis=1)[:, 0]


def rollout(params, state, key):
    """Plays num_steps actions in every game. Returns arrays of shape (num_steps, NUM_ENVS, ...)."""

    def step(state, key):
        action_key, env_key = jax.random.split(key)
        obs = jax.vmap(env.observe)(state)
        logits, value_logits = network.apply(params, jax.vmap(features)(obs))
        log_probs = log_policy(logits, state.legal_action_mask)
        action = jax.random.categorical(action_key, log_probs)
        next_state = jax.vmap(env_step)(state, action, jax.random.split(env_key, NUM_ENVS))
        return next_state, Transition(
            obs=obs,
            legal=state.legal_action_mask,
            player=state.current_player,
            action=action,
            log_prob=select(log_probs, action),
            value=(jax.nn.softmax(value_logits) * BINS).sum(axis=1),
            reward=next_state.rewards / REWARD_SCALE,
            done=next_state.terminated,
        )

    return jax.lax.scan(step, state, jax.random.split(key, cfg.num_steps))


def gae(t, gae_lambda):
    """The advantages of the actions in one game sequence, each player on its own. There is no discount.

    The second output is False for the last action of a player if its game goes on after the rollout:
    the result of this action is not known."""

    def step(carry, t):
        advantage, next_value, rewards, known = carry  # one entry per player
        advantage, next_value, rewards = [jnp.where(t.done, 0.0, x) for x in (advantage, next_value, rewards)]
        known = known | t.done
        rewards = rewards + t.reward
        delta = rewards[t.player] + next_value[t.player] - t.value
        new = jnp.where(known[t.player], delta + gae_lambda * advantage[t.player], 0.0)
        carry = (
            advantage.at[t.player].set(new),
            next_value.at[t.player].set(t.value),
            rewards.at[t.player].set(0.0),
            known.at[t.player].set(True),
        )
        return carry, (new, known[t.player])

    init = (jnp.zeros(4), jnp.zeros(4), jnp.zeros(4), jnp.zeros(4, bool))
    return jax.lax.scan(step, init, t, reverse=True)[1]


def value_loss_fn(value_logits, target):
    """Cross-entropy to a normal distribution around the target (HL-Gauss, Farebrother et al. 2024)."""
    width = BINS[1] - BINS[0]
    edges = jnp.append(BINS - width / 2, BINS[-1] + width / 2)
    target = jnp.clip(target, BINS[0], BINS[-1])
    probs = jnp.diff(jax.scipy.stats.norm.cdf(edges, target[:, None], 0.75 * width))
    probs = probs / probs.sum(axis=1, keepdims=True)
    return -(probs * jax.nn.log_softmax(value_logits)).sum(axis=1)


def loss_fn(params, minibatch, ent_coef):
    t, advantage, target, known = minibatch
    logits, value_logits = network.apply(params, jax.vmap(features)(t.obs))
    log_probs = log_policy(logits, t.legal)
    log_ratio = select(log_probs, t.action) - t.log_prob
    ratio = jnp.exp(log_ratio)
    clipped_ratio = jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps)
    metrics = {
        "policy_loss": -jnp.minimum(ratio * advantage, clipped_ratio * advantage),
        "value_loss": value_loss_fn(value_logits, target),
        "entropy": -(jnp.exp(log_probs) * log_probs).sum(axis=1),
        "kl": ratio - 1 - log_ratio,
    }
    metrics = {name: jnp.average(x, weights=known) for name, x in metrics.items()}
    loss = metrics["policy_loss"] - ent_coef * metrics["entropy"] + cfg.value_coef * metrics["value_loss"]
    return loss, metrics


def switch(first, final):
    return lambda step: jnp.where(step < cfg.switch_at * NUM_MINIBATCHES, first, final)


def update(train_state, t, key):
    """One pass over the data of a rollout, in random minibatches."""
    advantage, known = jax.vmap(gae, in_axes=(1, None), out_axes=1)(t, cfg.gae_lambda)
    target = t.value + jax.vmap(gae, in_axes=(1, None), out_axes=1)(t, cfg.value_lambda)[0]

    def mean(x):  # over the data of all GPUs
        return jax.lax.psum((x * known).sum(), "gpu") / jax.lax.psum(known.sum(), "gpu")

    explained_variance = 1 - mean((target - t.value) ** 2) / mean((target - mean(target)) ** 2)
    advantage = advantage - mean(advantage)
    advantage = advantage / (jnp.sqrt(mean(advantage**2)) + 1e-8)
    data = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), (t, advantage, target, known))

    def sgd_step(train_state, rows):
        minibatch = jax.tree.map(lambda x: x[rows], data)
        ent_coef = switch(cfg.ent_coef, cfg.ent_coef_final)(train_state.step)
        grads, metrics = jax.grad(loss_fn, has_aux=True)(train_state.params, minibatch, ent_coef)
        return train_state.apply_gradients(grads=jax.lax.pmean(grads, "gpu")), metrics

    rows = jax.random.permutation(key, cfg.num_steps * NUM_ENVS).reshape(NUM_MINIBATCHES, -1)
    train_state, metrics = jax.lax.scan(sgd_step, train_state, rows)
    metrics = jax.lax.pmean(jax.tree.map(jnp.mean, metrics), "gpu")
    return train_state, {**metrics, "explained_variance": explained_variance}


@partial(jax.pmap, axis_name="gpu")
def train_step(train_state, env_state, key):
    rollout_key, update_key = jax.random.split(key)
    env_state, t = rollout(train_state.params, env_state, rollout_key)
    train_state, metrics = update(train_state, t, update_key)
    return train_state, env_state, metrics


def main():
    print(cfg)
    key, network_key, env_key = jax.random.split(jax.random.PRNGKey(cfg.seed), 3)
    env_state = jax.pmap(jax.vmap(env.init))(jax.random.split(env_key, (NUM_GPUS, NUM_ENVS)))
    params = network.init(network_key, features(env.observe(env.init(env_key)))[None])
    optimizer = optax.adamw(switch(cfg.lr, cfg.lr_final), eps=1e-5)
    train_state = TrainState.create(apply_fn=network.apply, params=params, tx=optimizer)
    train_state = jax.tree.map(lambda x: jnp.stack([x] * NUM_GPUS), train_state)  # a copy for each GPU

    start = time.time()
    for i in range(1, cfg.num_updates + 1):
        key, step_key = jax.random.split(key)
        train_state, env_state, metrics = train_step(train_state, env_state, jax.random.split(step_key, NUM_GPUS))
        if i % cfg.log_interval == 0:
            metrics = "  ".join(f"{name} {x[0]:.4f}" for name, x in metrics.items())
            print(f"update {i}  {(time.time() - start) / 3600:.2f} h  {metrics}", flush=True)
        if i % cfg.save_interval == 0 or i == cfg.num_updates:
            params = jax.device_get(jax.tree.map(lambda x: x[0], train_state.params))
            with open(f"{cfg.env}_{i}.msgpack", "wb") as f:
                f.write(serialization.to_bytes(params))


if __name__ == "__main__":
    main()
