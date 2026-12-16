# Supported Mahjong Games

MahJax currently implements 4-player Japanese Riichi Mahjong variants.
To get familiar with the basic rules, please refer to the official rulebook:
[European Riichi Mahjong Rules (2025, EN)](http://mahjong-europe.org/portal/images/docs/Riichi-rules-2025-EN.pdf).

While different variants require different strategies due to their specific rules, we believe the core skills they demand are the same:

- Efficient tile and hand evaluation (reasonable combination calculation)
- Risk management (defense vs. attack)
- Reading and inferring opponents’ hands

MahJax currently provides both **No-Red Mahjong** and **Red Mahjong** variants.

The “red” in red mahjong refers to **additional dora tiles assigned to 5 tiles** (usually 5m, 5p, 5s). This has a large impact on strategy:

- In **no red** mahjong, players must rely more on *yaku* (hand patterns) to increase score.
- In **red** mahjong, players prioritize **efficiency** to complete a winning hand quickly and must pay closer attention to **risk**, as the average hand value is higher and the chance of dealing into a high-value RON increases.

---

## No Red Mahjong

Although no red dora rules are not as popular in the gaming industry or in existing Mahjong AI research, they are widely played in Japan. Some professional leagues adopting this style include:

- [Japan Professional Mahjong League](https://www.ma-jan.or.jp/activity/game_rule.html)
- [Nihon Pro Mahjong](https://npm2001.com/about/rule/)
- [SAIKOUISEN](https://saikouisen.com/about/rules/)

These rules emphasize careful yaku construction and more traditional scoring without the volatility introduced by red dora.

---

## Red Mahjong

Red mahjong, especially the rule set used by [Tenhou](https://tenhou.net/), is currently the **most popular** variant both in AI research and in commercial online games.
MahJax includes a `red_4p` environment with red fives.

### Research Projects Using/Targeting Red Rules

- [Suphx](https://arxiv.org/abs/2003.13590): First top-player level mahjong agent trained by Deep RL.
- [Mjx](https://github.com/mjx-project/mjx): C++-based simulator for Tenhou rules.
- [Mortal](https://github.com/Equim-chan/Mortal): Rust-based simulator and agent training code. They also provide a [reviewer](https://mjai.ekyu.moe/) powered by their trained agent.
- [NAGA](https://naga.dmv.nico/naga_report/top/): Agent that reached 10-dan on Tenhou. They also provide a service to review play logs with the agent.

### Games Using/Supporting Red Rules

- [Tenhou](https://tenhou.net/)
- [Mahjong Soul](https://mahjongsoul.yo-star.com/) (There are minor differences.)

These environments typically feature fast-paced play and high average hand values, making them attractive both for players and for AI research.

---

## Configurable Rules

The 4-player and the 3-player games take their rules from a `GameConfig` (`mahjax.common.config`). The defaults are Tenhou's: `mahjax.RED` and `mahjax.NO_RED` for `red_4p` and `no_red_4p`, and `RED` and `NO_RED` of `mahjax.mahjong_3p.config` for `red_3p` and `no_red_3p`.
Change any rule with `dataclasses.replace`, or build a `GameConfig` from a config file:

```python
import dataclasses

import mahjax
from mahjax.common.config import GameConfig
from mahjax.mahjong_4p.env import Mahjong4p

# Tenhou's rules without red fives, with 10-30 uma
rules = dataclasses.replace(mahjax.RED, use_red_fives=False, uma=(30_000, 10_000, -10_000, -30_000))
env = Mahjong4p(game_config=rules, round_mode="half")

# From the tables of a config file (JSON, YAML, ...): lists become tuples
env = Mahjong4p(game_config=GameConfig(**{**dataclasses.asdict(mahjax.RED), "riichi_min_live_draws": 1}))
```

The rules are plain Python values, fixed when the env is compiled. A value of the wrong kind raises a `TypeError` that names the rule.

| Rule | Field | Tenhou (`RED`) |
|---|---|---|
| Red fives | `use_red_fives` | yes |
| Ippatsu, kan dora, ura dora | `enable_ippatsu`, `enable_kan_dora`, `enable_ura_dora` | yes |
| An open or added kan's indicator turns over at once (即乗り), not after the discard | `kan_dora_at_once` | no |
| Double and triple ron; otherwise the first player after the discarder wins (頭ハネ) | `allow_double_ron` | yes |
| Abortive draws: nine terminals, four winds, four riichi, four kans, three rons (途中流局) | `enable_special_abortive_draw` | yes |
| Nagashi mangan | `enable_nagashi_mangan` | yes |
| At an exhaustive draw, no tenpai on a tile the player holds all four of, melds included | `tenpai_counts_melded_copies` | no |
| 30 fu 4 han and 60 fu 3 han paid as a mangan (切り上げ満貫) | `enable_kiriage_mangan` | no |
| 13 han and up is a yakuman (数え役満); otherwise a sanbaiman | `enable_kazoe_yakuman` | yes |
| Fu of the pair of the double wind | `double_wind_pair_fu` | 4 |
| Pao for big three dragons and big four winds | `enable_pao` | yes |
| Pao for four kans | `pao_four_kans` | no |
| The liable player pays only the yakuman they made certain | `pao_own_yakuman_only` | no |
| The liable player pays the honba, also on a ron | `pao_liable_pays_honba` | yes |
| After a chi, the other end of the sequence may be discarded (筋喰い替え) | `allow_suji_kuikae` | no |
| Riichi: live-wall tiles left after the draw | `riichi_min_live_draws` | 4 |
| Riichi needs 1,000 points | `riichi_needs_1000` | yes |
| Points to start, and to return (返し) | `starting_points`, `return_points` | 25,000, 30,000 |
| Uma (順位点), by place | `uma` | none |
| Uma by how many players end at the return points or more (浮き) | `uki_uma` | none |
| Tied players share the uma of their places (otherwise the seat order ranks them) | `split_tied_uma` | no |
| A player below zero ends the game (トビ) | `bust_ends_game` | yes |
| The dealer who is top at the last round may stop (アガリやめ) | `enable_agari_yame` | yes |
| Extra rounds when nobody has the return points (西入) | `enable_extra_rounds` | yes |
| Riichi sticks left at the end go to the top; otherwise nobody gets them (供託) | `leftover_sticks_to_top` | yes |

At three players the uma has three places and `uki_uma` four rows, and 筋喰い替え does not come up (no chi). Left at `None`, `starting_points`, `return_points` and `riichi_min_live_draws` take the table's: 25,000, 30,000 and 4 at four players, 35,000, 40,000 and 3 at three.

Under pao, a closed kan counts among the dragon or wind sets shown, and a closed kan that completes them makes nobody liable.
Tied players who share the uma take each their share rounded down to 100 points, and the one who sat nearest the first dealer the rest.

Not configurable yet:

- After riichi, a closed kan is allowed when it leaves the waits as they were. Some rule books also ask that it keep the sets of the hand.
- A tenpai player always shows the hand at an exhaustive draw, as on Tenhou: no noten declaration.
- No 人和, and no ron on a closed kan for thirteen orphans.

### Presets

`mahjax.mahjong_4p.config` has whole configs to start from: `TENHOU` (`RED`) and `TENHOU_NO_RED` (`NO_RED`), and as examples `RENMEI`, `SAIKOUISEN`, `KYOUKAI` and `MLEAGUE`, after the rules that some Japanese professional leagues publish.
The examples are not official: each sets every field, with a comment on what it follows and on what it assumes where its rule book is silent.

```python
from mahjax.mahjong_4p.config import SAIKOUISEN

env = Mahjong4p(game_config=dataclasses.replace(SAIKOUISEN, enable_ippatsu=False))
```

---

## Future Pathways

Planned future extensions for MahJax include:

- Supporting additional **4-player Japanese Riichi Mahjong** rule sets
- Integrating **3-player Japanese Mahjong** rules

These expansions aim to make MahJax a more comprehensive platform for both Mahjong AI research and gameplay experimentation.
