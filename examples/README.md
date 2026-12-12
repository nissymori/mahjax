# Behavior Cloning and RL for Single-Round Mahjong

This repository provides a complete pipeline for training Mahjong agents in a **single-round** "no red dora" setting (the game ends after one round regardless of the outcome).

The code covers three main steps:
1. **Data Collection:** Collecting gameplay data using a rule-based agent ([`collect_offline_data.py`](https://github.com/nissymori/mahjax/blob/main/examples/collect_offline_data.py).
2. **Behavior Cloning (BC):** Training a baseline model using supervised learning ([`bc.py`](https://github.com/nissymori/mahjax/blob/main/examples/bc.py).
3. **Reinforcement Learning (RL):** Training a PPO agent with regularization towards the BC model ([`ppo_with_reg.py`](https://github.com/nissymori/mahjax/blob/main/examples/ppo_with_reg.py).

<div align="center">
<img src="https://github.com/nissymori/mahjax/blob/main/examples/assets/no_red_rlresults.png" width="90%">
<figcaption>RL results against the BC agent in Single-Round No Red Mahjong. Average rank is evaluated vs base BC policy and random policy.</figcaption>
</div>

### Data Collection
We collect training data using a hand-crafted rule-based agent (designed to minimize shanten, etc.). Please refer to [`mahjax/mahjong_4p/players.py`](https://github.com/nissymori/mahjax/blob/main/mahjax/mahjong_4p/players.py) for implementation details.

In this example, we adopt a Transformer architecture that utilizes dictionary-based observations.
- **Network Architecture:** Refer to [`networks/`](https://github.com/nissymori/mahjax/blob/main/examples/networks/) for details.
- **Observation Semantics:** See the [observation reference](https://nissymori.github.io/mahjax/api/#observation-envobserve). `no_red_4p` is `red_4p` with the `NO_RED` preset and has the same observation.
- **Network Input:** `env.observe` returns a dict, and [`networks/red_feature.py`](https://github.com/nissymori/mahjax/blob/main/examples/networks/red_feature.py) turns it into tokens. For a CNN, write your own function from the dict to planes ([example](https://github.com/nissymori/mahjax#network-input)).

### Behavior Cloning and RL with Regularization

For the RL phase, we use the pretrained BC agent as a regularizer to enhance sample efficiency. In addition to the standard PPO loss, we add a KL-divergence penalty that keeps the policy close to the BC agent during training.

While this may not be the definitive method for creating a superhuman agent, it effectively lowers the average rank against the baseline to below 2.5 (see figure). We provide this as a **minimal working example** for improving Mahjong agents.

### Usage

**Installation**
```bash
pip install -U pip && pip install -r requirements.txt
```

Data collection
```
python collect_offline_data.py dataset_path=XXX
```

Behavior cloning
```
python bc.py dataset_path=XXX save_model_path=YYY
```

RL
```
python ppo_with_reg.py seed=0 pretrained_model_path=YYY
```

### Reference

- [Yu+2025](https://arxiv.org/abs/2510.18183): We referenced this implementation for PPO components tailored to competitive multi-player imperfect-information games, specifically regarding GAE and KL regularization.
- [Abe+2023](https://arxiv.org/abs/2305.16610): Discusses regularization-based algorithms in imperfect-information games.

