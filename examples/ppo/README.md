# Train a Mahjong Agent for Your Rules

In mahjong, optimal play depends heavily on the rule set and the scoring objective—different placement bonuses or tile sets (such as red fives) change which risks are worth taking. Consequently, a single agent cannot be optimal across all variants; each rule set benefits from a dedicated model.

This example provides a clean, **3-file (~430-line) PPO implementation** to train a fairly strong agent from scratch in under a day on a single 8-GPU machine:

- **Pure self-play:** A single network controls all four seats and learns exclusively from its own games—no human replay data or tree search.
- **No Global Reward Prediction (GRP):** Unlike [Suphx](https://arxiv.org/abs/2003.13590), Mortal, and Epsilon-Prism, it does not train an auxiliary model to predict final outcomes from intermediate round scores. It learns directly from round-by-round score changes and final placement bonuses.
- **Easy to customize:** Modify the input features, rule set, network architecture, or training algorithm, and retrain.

| File | Description |
|---|---|
| `feature.py` | Converts MahJax observations into network input features |
| `network.py` | ResNet architecture with policy and value heads (5.6M parameters) |
| `ppo.py` | PPO training loop (hyperparameters are defined at the top) |

---

## Quickstart

### 1. Installation
Python 3.11 or newer is required. First, install [JAX](https://docs.jax.dev/en/latest/installation.html) with GPU support for your environment, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

*(Tested with JAX `0.4.28`; newer versions have not yet been verified.)*

### 2. Play Against the Trained Agent
Launch the MahJax web UI, open `http://localhost:8000` in your browser, and start a four-player game with red fives (`red_4p`). The PPO agent is selected as the default opponent:

```bash
uvicorn mahjax.ui.app:create_app --factory
```

- Requires `flax` (included in `requirements.txt`); without `flax`, the UI falls back to a rule-based opponent.
- Weights are downloaded automatically on the first game.

### 3. Train From Scratch
```bash
python ppo.py
```

- Full training runs for **6,000 updates** (~8.6 seconds per update on 8× A100 GPUs).
- If training with fewer GPUs, reduce `num_envs` and `minibatch_size` accordingly.

---

## Trained Agent & Scoring Rules

| Rules | Model ID | Training Time (8× NVIDIA A100) | Training Games (Hanchan) |
|---|---|---|---|
| Four-player Riichi mahjong with red fives ([Tenhou](https://tenhou.net) rules) | `red_4p_ppo_v0` | 16 hours | ~18 million |

- **Weights:** Hosted on [Hugging Face](https://huggingface.co/nissymorimori/mahjax-baselines) and loaded via `mahjax.make_baseline_model`.
- **Training Objective:** East-South games (hanchan) optimizing raw score change plus Tenhou placement bonuses (**+35,000** for 1st, **+5,000** for 2nd, **−15,000** for 3rd, **−25,000** for 4th)—not Tenhou rank (*dan*) points.

<details>
<summary><strong>Details: How the placement bonuses (+35k / +5k / −15k / −25k) are calculated</strong></summary>

Each player starts with 25,000 points, and final scores are settled against a 30,000-point baseline (meaning each player effectively contributes a 5,000-point ante, and 1st place receives the 20,000-point *oka*). Combined with a 10-20 *uma* (+20,000 / +10,000 / −10,000 / −20,000), the net placement bonuses are:

| Place | Baseline Offset (30,000) | Oka | Uma | Net Placement Bonus |
|---|---|---|---|---|
| 1st | −5,000 | +20,000 | +20,000 | **+35,000** |
| 2nd | −5,000 | — | +10,000 | **+5,000** |
| 3rd | −5,000 | — | −10,000 | **−15,000** |
| 4th | −5,000 | — | −20,000 | **−25,000** |

</details>

> **Important:** **Do not use this agent on Tenhou** or any other online mahjong platform, as players expect human opponents. Furthermore, this agent is not optimized for Tenhou's ranking ladder because it was not trained on *dan* points.

---

## Evaluation Results

We evaluate agents across two distinct objectives (20,000 East-South games per row; greedy argmax actions; `±` denotes one standard error; break-even average placement is `2.500`):

- **Points per game:** Net score change plus our placement bonuses (+35,000 / +5,000 / −15,000 / −25,000) — *optimized by our agent*.
- **Ranking points per game:** Tenhou 7-*dan* ladder points (+90 / +45 / 0 / −135), depending solely on placement — *optimized by Epsilon-Prism*.

| Focal Agent (1 seat) | Opponents (3 seats) | Points / Game | Ranking Points (*Dan*) / Game | Average Place | 1st / 2nd / 3rd / 4th (%) |
|---|---|---|---|---|---|
| **Ours** | Mortal | +1,430 ± 240 | +1.8 ± 0.6 | 2.477 ± 0.007 | 25.8 / 24.9 / 25.1 / 24.2 |
| Mortal | **Ours** | −1,770 ± 250 | −1.9 ± 0.6 | 2.529 ± 0.007 | 23.5 / 25.7 / 25.1 / 25.6 |
| **Ours** | Epsilon-Prism v760 | +450 ± 250 | −5.0 ± 0.6 | 2.534 ± 0.008 | 26.4 / 22.6 / 22.0 / 28.9 |
| Epsilon-Prism v760 | **Ours** | −830 ± 230 | +4.0 ± 0.5 | 2.480 ± 0.007 | 23.2 / 27.1 / 28.1 / 21.6 |

### Key Takeaways
- **Vs. Mortal:** Our agent outperforms Mortal across all metrics.
- **Vs. Epsilon-Prism:** Each agent excels at its respective training objective, illustrating how reward design shapes play style:
  - **Our scoring system** rewards 1st place heavily (+30,000 jump from 2nd to 1st), encouraging aggressive play (26.4% 1st-place rate, 28.9% 4th-place rate).
  - **Tenhou's 7-*dan* system** penalizes 4th place steeply (−135 drop from 3rd to 4th), leading Epsilon-Prism to play defensively (only 21.6% 4th-place rate).

**Baselines:**
- **Mortal**[^mortal]: [Mortal](https://github.com/Equim-chan/Mortal), trained via supervised learning on human replays from Tenhou and Mahjong Soul.
- **Epsilon-Prism v760**: The [`epsilon-prism-v760`](https://github.com/KoutaChan/Epsilon/releases/tag/epsilon-prism-v760) release of [Epsilon](https://github.com/KoutaChan/Epsilon), trained via self-play specifically for Tenhou ranking points.

[^mortal]: Because the original Mortal weights are not publicly released, we use third-party weights trained with the official Mortal codebase: [haor/Mortal-S42](https://huggingface.co/haor/Mortal-S42).

---

## Customizing Network Input Features

MahJax returns observations as a [dictionary of compact arrays](https://nissymori.github.io/mahjax/api/#observation-envobserve) representing everything visible to the active player. In `feature.py`, the `features` function converts this dictionary into **889 feature channels** across the 34 tile types:

| Channels | Description |
|---|---|
| 110 | Hand and tile states: shanten and waits after each candidate discard, dora indicators, visible tile counts, and discarder IDs |
| 160 | Open melds across all four players |
| 576 | Ordered discard histories for all four players |
| 43 | Table state: riichi status, scores, round, seat/prevailing winds, and the winning/claimable tile |

- **Retraining required:** If you modify `features`, you must retrain the network from scratch.
- **Memory optimization:** `ppo.py` stores raw observation dictionaries in the rollout buffer (**2 KB/step**) and expands them into feature tensors (**121 KB/step**) on the fly just before the forward pass.
