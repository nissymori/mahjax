# Train a mahjong agent for your rules

In mahjong, the best way to play is different for each set of rules and for each goal. Other placement points or other
tiles change which risks are worth it. So one strong agent is not enough: each set of rules needs its own.

This example is simple PPO code that trains a strong agent for the rules that you choose. It starts from random
weights and needs less than one day on one machine with 8 GPUs. The method is plain PPO in pure self-play: one network
plays all four seats and learns only from its own games. It uses no human games and no search.

It also uses no GRP (global reward prediction). [Suphx](https://arxiv.org/abs/2003.13590), Mortal and Epsilon-Prism train
a second model that predicts the result of the game from the scores after each round, and learn from its predictions. The
reward of our agent is only what the game counts: the change of its score in each round, and the placement points at the
end of the game.

The code is short: three files, about 430 lines. We think that it is a good start for your own agent: change the input,
the network or the training, and train again.

| File | Contents |
|---|---|
| `feature.py` | The input of the network, made from an observation of MahJax |
| `network.py` | The network: a ResNet with a policy head and a value head, 5.6 million parameters |
| `ppo.py` | The training. The settings are at the top |

## The trained agent

| Rules | Model id | Training time on 8 NVIDIA A100 | Games of training (hanchan) |
|---|---|---|---|
| Riichi mahjong with red fives, as on [Tenhou](https://tenhou.net) | `red_4p_ppo_v0` | 16 hours | About 18 million |

The weights are on [Hugging Face](https://huggingface.co/nissymorimori/mahjax-baselines). MahJax loads them by the model id
(`mahjax.make_baseline_model`), and its UI offers the agent as an opponent.

The agent plays East-South games (hanchan). Its goal is the change of its score over the game, plus the placement points
of Tenhou's games. Each player starts with 25,000 points, but the result is counted from 30,000: so each player pays
5,000, and 1st place gets the 20,000 (the oka). The uma of 10-20 then gives +20,000, +10,000, −10,000 and −20,000:

| Place | From 30,000 | Oka | Uma | Placement points |
|---|---|---|---|---|
| 1st | −5,000 | +20,000 | +20,000 | **+35,000** |
| 2nd | −5,000 | | +10,000 | **+5,000** |
| 3rd | −5,000 | | −10,000 | **−15,000** |
| 4th | −5,000 | | −20,000 | **−25,000** |

These are not the ranking points of Tenhou's ranks (dan). The results below count those too.

**Do not play on Tenhou with this agent**, or on other online services. The players there expect to play against people.
The agent is also not the best for Tenhou's ranks: it did not learn for their ranking points.

The weights come from a longer research version of this code, with the same training method. Its training time includes
test games. `ppo.py` plays no test games and needs about 14 hours.

## Results

The table below counts two goals:

- *Points per game*: the change of a player's score in one game, plus our placement points (+35,000 for 1st place,
  +5,000 for 2nd, −15,000 for 3rd, −25,000 for 4th). This is the goal of our agent.
- *Ranking points per game*: the ranking points of a Tenhou 7-dan player, +90 for 1st place, +45 for 2nd, 0 for 3rd,
  −135 for 4th. They count only the place. This is the goal of Epsilon-Prism.

An average place of 2.5 is even, and ± is one standard error. All players always take their best move.

### Games against other AIs

20,000 games (hanchan) in each row:

| One agent | Three opponents | Points per game | Ranking points (dan) per game | Average place | 1st / 2nd / 3rd / 4th (%) |
|---|---|---|---|---|---|
| **Ours** | Mortal | +1,430 ± 240 | +1.8 ± 0.6 | 2.477 ± 0.007 | 25.8 / 24.9 / 25.1 / 24.2 |
| Mortal | **Ours** | −1,770 ± 250 | −1.9 ± 0.6 | 2.529 ± 0.007 | 23.5 / 25.7 / 25.1 / 25.6 |
| **Ours** | Epsilon-Prism v760 | +450 ± 250 | −5.0 ± 0.6 | 2.534 ± 0.008 | 26.4 / 22.6 / 22.0 / 28.9 |
| Epsilon-Prism v760 | **Ours** | −830 ± 230 | +4.0 ± 0.5 | 2.480 ± 0.007 | 23.2 / 27.1 / 28.1 / 21.6 |

Our agent is ahead of Mortal in all columns.

Against Epsilon-Prism, each agent is ahead at the goal of its own training: our agent in points, Epsilon-Prism in ranking
points. This is what the claim at the top expects: the best way to play depends on the goal. Our placement points make
the step from 2nd to 1st place the largest (30,000 points), and our agent plays for 1st place: it is 1st in 26.4% of its
games, but also 4th in 28.9%. The ranking points make the step from 3rd to 4th place the largest (135), and Epsilon-Prism
plays to keep out of 4th place: it is 4th in only 21.6% of its games. We think that this is an interesting example of how
the goal changes the play.

- **Mortal**[^mortal]: the program [Mortal](https://github.com/Equim-chan/Mortal). It learned from human games on Tenhou
  and Mahjong Soul.
- **Epsilon-Prism v760**: the [release](https://github.com/KoutaChan/Epsilon/releases/tag/epsilon-prism-v760) of
  [Epsilon](https://github.com/KoutaChan/Epsilon). It learned from its own games, as ours, but for the ranking points.

[^mortal]: The author of Mortal does not publish weights. We used the weights that a third party trained with the code of
    Mortal and published on Hugging Face: [haor/Mortal-S42](https://huggingface.co/haor/Mortal-S42).

## Install

You need Python 3.11 or newer. Install [JAX](https://docs.jax.dev/en/latest/installation.html) for your GPU first. Then, in
this directory:

```bash
pip install -r requirements.txt
```

We used JAX 0.4.28. Newer versions are not tested yet.

## Train

```bash
python ppo.py
```

`ppo.py` saves the weights every 500 updates. The full training has 6,000 updates, and one takes 8.6 seconds on 8 A100. If
you have fewer GPUs, make `num_envs` and `minibatch_size` smaller.

## The input of the network

MahJax returns what the player to move can see, as a
[dict of small arrays](https://nissymori.github.io/mahjax/api/#observation-envobserve). The input of the network is yours
to choose. Ours is in `feature.py`: the function `features` turns the dict into channels over the 34 tile types.

| Channels | Contents |
|---|---|
| 110 | The hand and the tiles: shanten and waits after each discard, dora, the copies that you see, who discarded a tile |
| 160 | The melds of the four players |
| 576 | The discards of the four players, in order |
| 43 | The table: riichi, scores, round, winds, the tile to call or win on |

To try another input, change `features` and train again. The trained weights fit only this one. `ppo.py` keeps the dicts
of a rollout and calls `features` just before the network: a dict takes 2 KB, its channels take 121 KB.

## Play against an agent

Start the UI of MahJax, open http://localhost:8000 and start a game of 赤あり (`red_4p`). PPO is the default opponent:

```bash
uvicorn mahjax.ui.app:create_app --factory
```

It needs Flax, which `requirements.txt` installs. Without Flax, the default opponent is Rule-based. The first game
downloads the weights.
