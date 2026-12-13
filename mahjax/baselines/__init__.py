# Copyright 2026 The Mahjax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Trained agents, loaded by their model id.

The weights are on Hugging Face. The first call downloads them, and every call checks their SHA-256. The network
needs Flax, which this module imports only when it loads a model.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Literal, Optional, Tuple

import jax
import jax.numpy as jnp

if TYPE_CHECKING:  # mahjax/__init__.py imports this module before mahjax.core
    from mahjax.core import EnvId

BaselineModelId = Literal["red_4p_ppo_v0"]

# One commit of the repository, so that a later upload cannot change what a release of MahJax loads.
_REPOSITORY = (
    "https://huggingface.co/nissymorimori/mahjax-baselines/resolve/f633cf152e5e1ef46620153973006f9e435f5765"
)


@dataclass(frozen=True)
class _Weights:
    env_id: EnvId
    url: str
    sha256: str


_MODELS: Dict[str, _Weights] = {
    # examples/ppo: PPO in self-play from random weights, East-South games with Tenhou's placement points.
    "red_4p_ppo_v0": _Weights(
        env_id="red_4p",
        url=f"{_REPOSITORY}/red_4p_ppo_v0.msgpack",
        sha256="f6b032d86c7120c735aaaa0c465fbdc8b23ab1a506d2f37d1946af9e60cdc47b",
    ),
}

# The value head of examples/ppo is a distribution over these values. 1.0 is 32,000 points, and MahJax counts
# in hundreds of points, as in state.rewards.
_VALUE_BINS = 193
_VALUE_RANGE = 3.0
_REWARD_SCALE = 320


def make_baseline_model(
    model_id: BaselineModelId, download_dir: Optional[str] = None
) -> Callable[[Dict[str, Any]], Tuple[jax.Array, jax.Array]]:
    """Load a trained agent.

    Returns ``model(obs) -> (logits, value)`` for one observation of ``env.observe`` of the agent's env
    (``red_4p`` for ``red_4p_ppo_v0``). ``logits`` are over all actions: the agent plays the legal action with the
    largest logit. ``value`` is what the player to move can expect to get from now to the end of the game, with the
    placement points, in hundreds of points as ``state.rewards``. Use ``jax.vmap(model)`` for a batch.

        env = mahjax.make("red_4p")
        model = mahjax.make_baseline_model("red_4p_ppo_v0")
        logits, value = model(env.observe(state))
        action = jnp.where(state.legal_action_mask, logits, -jnp.inf).argmax()

    The weights (22 MB) are downloaded once into ``download_dir``, by default ``~/.cache/mahjax``. The network runs
    in float32. Needs Flax (``pip install flax``).
    """
    if model_id not in _MODELS:
        raise ValueError(f"Unknown model id {model_id!r}. Available: {', '.join(sorted(_MODELS))}")
    weights = _MODELS[model_id]
    try:
        from flax import serialization
    except ImportError as err:
        raise ImportError(f"{model_id} needs Flax: pip install flax") from err

    import mahjax
    from mahjax.baselines.ppo_feature import features
    from mahjax.baselines.ppo_network import ActorCritic

    directory = Path(download_dir) if download_dir is not None else _default_dir()
    path = _fetch(weights.url, weights.sha256, directory / weights.url.rsplit("/", 1)[1])
    params = serialization.msgpack_restore(path.read_bytes())
    network = ActorCritic(mahjax.make(weights.env_id).num_actions, num_bins=_VALUE_BINS, dtype=jnp.float32)
    bins = jnp.linspace(-_VALUE_RANGE, _VALUE_RANGE, _VALUE_BINS) * _REWARD_SCALE

    def model(obs: Dict[str, Any]) -> Tuple[jax.Array, jax.Array]:
        logits, value_logits = network.apply(params, features(obs)[None])
        return logits[0], (jax.nn.softmax(value_logits[0]) * bins).sum()

    return model


def _default_dir() -> Path:
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(cache) / "mahjax"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(url: str, sha256: str, path: Path) -> Path:
    """The file at ``path``, downloaded from ``url`` if it is missing or not the expected file."""
    if path.exists() and _sha256(path) == sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as f:
            shutil.copyfileobj(response, f)
        digest = _sha256(part)
        if digest != sha256:
            raise OSError(f"{url} has SHA-256 {digest}, not {sha256}")
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
    return path


__all__ = ["BaselineModelId", "make_baseline_model"]
