<div align="center">
<img src="https://raw.githubusercontent.com/nissymori/mahjax/main/docs/assets/logo.svg" width="35%">
</div>

<br>

<div align="center">
  <img src="https://raw.githubusercontent.com/nissymori/mahjax/main/docs/assets/red_mahjong_random_ja.gif" width="46%">
  <img src="https://raw.githubusercontent.com/nissymori/mahjax/main/docs/assets/red_mahjong_random_en.gif" width="46%">
</div>

# MahJax

[![PyPI](https://img.shields.io/pypi/v/mahjax.svg)](https://pypi.org/project/mahjax)
[![License](https://img.shields.io/pypi/l/mahjax.svg)](https://pypi.org/project/mahjax)
[![Supported Python versions](https://img.shields.io/pypi/pyversions/mahjax.svg)](https://pypi.org/project/mahjax)
[![arXiv](https://img.shields.io/badge/arXiv-2605.20577-b31b1b.svg)](https://arxiv.org/abs/2605.20577)
[![Documentation](https://img.shields.io/badge/docs-available-8CA1AF?logo=readthedocs&logoColor=fff)](https://nissymori.github.io/mahjax/)

**A GPU-Accelerated Mahjong Simulator for Reinforcement Learning in [JAX](https://github.com/google/jax)**

> [!NOTE]
> Japanese Riichi Mahjong is a challenging multi-agent RL environment with *imperfect information*, *stochastic dynamics*, *more than two players*, and *high-dimensional observations*.
> MahJax aims to make Mahjong research more accessible to a broader RL community.
> For newcomers, please see our [basic introduction](https://nissymori.github.io/mahjax/mahjong-basics/) and the *bilingual visualization*.


## Overview

- 🚀 **Vectorized Environment:** Extremely fast (approx. **6M steps/sec** on 8x A100 GPUs; see [Speed](#speed)).
- 🎨 **Rich Visualization:** a browser UI that also plays states back in notebooks, with bilingual tiles **for those unfamiliar with Kanji**.
- 🎮 **Playable Interface:** A web-based UI allows you to play directly against the agents you train.
- 📚 **RL Examples:** PPO from scratch for full games, with a trained agent to play against, in [`examples/`](https://github.com/nissymori/mahjax/tree/main/examples).

For more details, please refer to the [Documentation](https://nissymori.github.io/mahjax/).

## Quick Start
### Install
MahJax is available on PyPI. Please make sure that your Python environment has `jax` and `jaxlib` installed, depending on your hardware setup.
```bash
pip install mahjax
```

📣 MahJax is currently under active development. If you prefer to use the latest codebase with the newest features, please clone the repository and install it in editable mode:

```bash
git clone https://github.com/nissymori/mahjax.git
cd mahjax
pip install -e .
```

> [!NOTE]
> The current API is still provisional and under active development, so it may change in future releases.

### Basic Usage
We basically follow the [Pgx](https://github.com/sotetsuk/pgx) API design.

```python
import jax
import jax.numpy as jnp
import mahjax
from mahjax.ui import save_html

batch_size = 10
rng = jax.random.PRNGKey(0)

# Initialize environment
env = mahjax.make(
    "red_4p",
    round_mode="single", # "single", "east" (tonpuusen), or "half" (hanchan)
    order_points=[0, 0, 0, 0], # Final score bonuses (uma), in hundreds of points
)

init_fn = jax.jit(jax.vmap(env.init))
step_fn = jax.jit(jax.vmap(env.step))
obs_fn = jax.jit(jax.vmap(env.observe))

# Initialize state
rng, subrng = jax.random.split(rng)
rngs = jax.random.split(subrng, batch_size)
state = init_fn(rngs)

# Step
rng, subrng = jax.random.split(rng)
rngs = jax.random.split(subrng, batch_size)
action = jnp.zeros((batch_size,), dtype=jnp.int8)
state = step_fn(state, action, rngs)

# Get observation
obs = obs_fn(state)

# Visualize the first game of the batch as a page that any browser opens
# (in a notebook, mahjax.ui.show draws it in the cell's output)
save_html(jax.tree_util.tree_map(lambda x: x[0], state), "state.html")
```

### Network Input

`env.observe(state)` returns what the player to move can see, as a dict of small arrays ([list of keys](https://nissymori.github.io/mahjax/api/#observation-envobserve)).
MahJax does not build the input of your network: write that function yourself. For example, planes over the 34 tile types for a CNN:

```python
def features(obs):  # one observation -> (34 tile types, channels)
    hand = obs["hand"][:, None] > jnp.arange(4)  # at least 1, 2, 3, 4 copies in my hand
    seen = obs["tiles_seen"][:, None] > jnp.arange(4)  # ... that I can see
    return jnp.hstack([hand, seen]).astype(jnp.float32)

obs = jax.vmap(env.observe)(state)
x = jax.vmap(features)(obs)  # (batch_size, 34, 8)
```

In a training loop, keep `obs` in the rollout and call `features` just before the network: one observation takes about 2 KB, 800 float32 planes more than 100 KB.
The PPO example makes 889 such channels in [`examples/ppo/feature.py`](https://github.com/nissymori/mahjax/blob/main/examples/ppo/feature.py).

## User interface
MahJax includes a web-based UI (FastAPI + JS) that allows you to play against built-in or custom agents directly in your browser.

### Running the UI

Install MahJax and start the server:
```bash
pip install mahjax
uvicorn mahjax.ui.app:create_app --factory --host 127.0.0.1 --port 8000
```
Open http://localhost:8000 to play. The bundled agents are `rule_based` and `random`. Saved games can be replayed from the menu. `mahjax.ui.show(states)` plays back states from Python with no server, in a notebook or as one HTML file. See the [UI guide](https://nissymori.github.io/mahjax/ui/).

### Playing Against Your Agent
Register your agent's `act(state, key) -> action` on the app before serving it:

```py
### my_ui_app.py
from mahjax.ui.app import create_app

from my_agent import act

app = create_app()
app.state.registry.add_agent(name="My agent", act=act, description="A trained policy")
```
Run `uvicorn my_ui_app:app --port 8000`.

## Supported Rules

Currently, MahJax supports the following rules:

| Rule | id | Status | Code |
|------|------|--------|------|
| No-Red Mahjong | `no_red_4p` | ✅ | [mahjong_4p](https://github.com/nissymori/mahjax/tree/main/mahjax/mahjong_4p) with `NO_RED` |
| Red Mahjong | `red_4p` | ✅ | [mahjong_4p](https://github.com/nissymori/mahjax/tree/main/mahjax/mahjong_4p) |
| No-Red Mahjong (3-player) | `no_red_3p` | ✅ | [mahjong_3p](https://github.com/nissymori/mahjax/tree/main/mahjax/mahjong_3p) with `NO_RED` |
| Red Mahjong (3-player) | `red_3p` | ✅ | [mahjong_3p](https://github.com/nissymori/mahjax/tree/main/mahjax/mahjong_3p) |
| Transparent Mahjong | `transparent_4p` | ✅ | [transparent_4p](https://github.com/nissymori/mahjax/tree/main/mahjax/transparent_4p) |
| Configurable Rules | - | ✅ | `GameConfig` of [mahjong_4p](https://github.com/nissymori/mahjax/tree/main/mahjax/mahjong_4p): see [Configurable Rules](https://nissymori.github.io/mahjax/rule/#configurable-rules) |

`red_4p` implements standard 4-player riichi mahjong with red fives.
Its rules follow [Tenhou](https://tenhou.net/), one of the most widely used online mahjong platforms in Japan.
For the detailed rules, see [Tenhou's manual](https://tenhou.net/man/) (in Japanese).

`no_red_4p` is `red_4p` with the `NO_RED` rule preset: no red fives, no double ron, no pao and no special abortive draws (`特殊流局`).
It runs on the same engine and has the same observation and action space as `red_4p`.

The rules of the 4-player game are a `GameConfig`: red fives, dora, double ron, pao, how a riichi or a hand is scored, the uma, when the game ends, and more.
Pass your own as `game_config` to play the same engine, with the same observation and action space, under other rules. See [Configurable Rules](https://nissymori.github.io/mahjax/rule/#configurable-rules).

`red_3p` is 3-player riichi mahjong (三人麻雀) with red fives, following Tenhou's 3-player rules: no 2m–8m, no chi, and norths set aside as dora (北抜き).
`no_red_3p` is `red_3p` with the `NO_RED` preset. See [3-Player Mahjong](https://nissymori.github.io/mahjax/mahjong_3p/) for the details.

`transparent_4p` is `red_4p` without red fives, with transparent tiles that all players see, also in the hands of the others, and with no dead wall. It is inspired by Washizu mahjong (鷲巣麻雀) of the manga *Akagi*. See [Transparent Mahjong](https://nissymori.github.io/mahjax/transparent_mahjong/) for the details.

You can configure the environment with:

- `id`: the rule set: `red_4p`, `no_red_4p`, `red_3p`, `no_red_3p` or `transparent_4p`
- `round_mode`: `single` for a single round, `east` for tonpuusen (East-only), or `half` for hanchan (East-South)
- `order_points`: final placement bonuses (uma), in hundreds of points like `score`. Defaults to the uma of the `GameConfig`: none on `red_4p`; pass `[300, 100, -100, -300]` for 10-30 uma

```python
env = mahjax.make(
    "red_4p",
    round_mode="single",
    order_points=[0, 0, 0, 0],
)
```

> [!NOTE]
> The observation features are not yet finalized (though the current version suffices for RL; see [examples/](https://github.com/nissymori/mahjax/tree/main/examples)).

## Speed

Steps per second of `env.step` with uniformly random legal actions, in half games (the default).
Each GPU steps 8,192 envs under `jax.vmap`, `jax.pmap` runs the GPUs in parallel, and a game that ends starts again.
The columns "+ observe" also call `env.observe` after every step.
Measured with MahJax 0.3.5 and JAX 0.4.28 on NVIDIA A100-SXM4-40GB GPUs.

| id | 1x A100 | 1x A100, + observe | 8x A100 | 8x A100, + observe |
|------|------:|------:|------:|------:|
| `no_red_4p` | 0.79M | 0.72M | 6.3M | 5.7M |
| `red_4p` | 0.78M | 0.71M | 6.2M | 5.7M |
| `no_red_3p` | 0.76M | 0.69M | 6.1M | 5.5M |
| `red_3p` | 0.75M | 0.68M | 6.0M | 5.4M |
| `transparent_4p` | 0.74M | 0.66M | 5.9M | 5.2M |

With fewer envs, a GPU makes fewer steps per second: with 1,024 envs on each GPU, `red_4p` makes 0.30M steps/sec on one A100 and 2.4M on eight.
To measure on your hardware, run this from a clone of the repository (it uses all local GPUs; `--devices 1` uses one):

```bash
python -I benchmarks/throughput.py --env red_4p --envs-per-device 8192 --observe
```


## See also

JAX-based environments
- [Pgx](https://github.com/sotetsuk/pgx): Board game environments such as Go, Chess, and Shogi.
- [Brax](https://github.com/google/brax): Robotics control.
- [Gymnax](https://github.com/RobertTLange/gymnax): Popular small-scale RL environments such as CartPole or bsuite.
- [Jumanji](https://github.com/instadeepai/jumanji): A diverse suite of RL environments (packing, routing, etc.).
- [Craftax](https://arxiv.org/abs/2402.16801): A JAX version of Crafter + Nethack.
- [JaxMARL](https://github.com/FLAIROx/JaxMARL): Multi-agent environments such as Hanabi.
- [Navix](https://github.com/epignatelli/navix): A JAX version of MiniGrid.

## Cite us
```bibtex
@article{nishimori2026mahjax,
  title         = {Mahjax: A GPU-Accelerated Mahjong Simulator for Reinforcement Learning in JAX},
  author        = {Nishimori, Soichiro and Okano, Shinri and Habara, Keigo and Koyamada, Sotetsu and Yu, Eason and Sugiyama, Masashi},
  journal       = {arXiv preprint arXiv:2605.20577},
  year          = {2026},
}
```

## Acknowledgement
- [sotetsuk](https://github.com/sotetsuk): For general advice on the development of MahJax based on his experience developing pgx.
- [habara-k](https://github.com/habara-k): For developing core JAX components such as shanten and Yaku calculation.
- [OkanoShinri](https://github.com/OkanoShinri): For the initial implementation of MahJax and its SVG visualization.
- [easonyu0203](https://github.com/easonyu0203): For advice on PPO implementation in a multi-player imperfect-information game.
