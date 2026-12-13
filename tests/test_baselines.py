"""The trained agents: the pinned weights, their download, and the copies of the input and the network of
examples/ppo in the package."""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import urllib.error
from pathlib import Path
from types import ModuleType

import jax
import jax.numpy as jnp
import pytest

import mahjax
from mahjax import baselines
from mahjax.baselines.ppo_feature import features

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "ppo"
HEX = set("0123456789abcdef")


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _states(seed: int, steps: int):
    """The states of one game with random legal moves."""
    env = mahjax.make("red_4p")
    step = jax.jit(env.step)
    key = jax.random.PRNGKey(seed)
    state = env.init(key)
    for _ in range(steps):
        yield state
        key, choice, deal = jax.random.split(key, 3)
        legal = state.legal_action_mask
        state = step(state, jax.random.choice(choice, legal.shape[0], p=legal / legal.sum()), deal)


def test_weights_are_pinned() -> None:
    for model_id, weights in baselines._MODELS.items():
        commit = weights.url.split("/resolve/")[1].split("/")[0]
        assert len(commit) == 40 and set(commit) <= HEX
        assert weights.url.endswith(f"/{model_id}.msgpack")
        assert len(weights.sha256) == 64 and set(weights.sha256) <= HEX
        assert weights.env_id in mahjax.available_envs()


def test_unknown_model_id() -> None:
    with pytest.raises(ValueError, match="Unknown model id"):
        mahjax.make_baseline_model("no_such_model")  # type: ignore[arg-type]


def test_fetch_checks_the_sha256(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"weights")
    url, sha256 = source.as_uri(), hashlib.sha256(b"weights").hexdigest()
    path = baselines._fetch(url, sha256, tmp_path / "cache" / "weights.msgpack")
    assert path.read_bytes() == b"weights"
    path.write_bytes(b"damaged")  # a damaged file in the cache is downloaded again
    assert baselines._fetch(url, sha256, path).read_bytes() == b"weights"
    with pytest.raises(OSError, match="SHA-256"):
        baselines._fetch(url, "0" * 64, tmp_path / "cache" / "other.msgpack")
    assert sorted(p.name for p in (tmp_path / "cache").iterdir()) == ["weights.msgpack"]


def test_features_equal_the_example() -> None:
    example = _load("example_feature", EXAMPLE / "feature.py")
    observe = jax.jit(mahjax.make("red_4p").observe)
    ours, theirs = jax.jit(features), jax.jit(example.features)
    for seed in range(3):
        for state in _states(seed, 60):
            obs = observe(state)
            assert jnp.array_equal(ours(obs), theirs(obs))


def test_network_equals_the_example() -> None:
    pytest.importorskip("flax")
    from mahjax.baselines.ppo_network import ActorCritic

    example = _load("example_network", EXAMPLE / "network.py")
    example.ResNet = functools.partial(example.ResNet, dtype=jnp.float32)  # compare in float32
    x = jax.random.normal(jax.random.PRNGKey(1), (2, 34, 889))
    theirs = example.ActorCritic(87)
    params = theirs.init(jax.random.PRNGKey(2), x)
    ours = ActorCritic(87, dtype=jnp.float32)
    assert jax.tree.structure(ours.init(jax.random.PRNGKey(2), x)) == jax.tree.structure(params)
    for a, b in zip(ours.apply(params, x), theirs.apply(params, x)):
        assert jnp.allclose(a, b, atol=1e-4)


def test_make_baseline_model(tmp_path: Path) -> None:
    pytest.importorskip("flax")
    try:
        model = mahjax.make_baseline_model("red_4p_ppo_v0", download_dir=str(tmp_path))
    except (urllib.error.URLError, TimeoutError) as err:
        pytest.skip(f"cannot download the weights: {err}")
    env = mahjax.make("red_4p")
    model = jax.jit(model)
    for state in _states(0, 20):
        logits, value = model(env.observe(state))
        assert logits.shape == state.legal_action_mask.shape and value.shape == ()
        assert state.legal_action_mask[jnp.where(state.legal_action_mask, logits, -jnp.inf).argmax()]
