# Transparent Mahjong

This table is inspired by Washizu mahjong (鷲巣麻雀) of the manga *Akagi* by Nobuyuki Fukumoto. MahJax has its own version of the rules: Tenhou's 4-player rules with the changes below. MahJax is not affiliated with or endorsed by Nobuyuki Fukumoto or Takeshobo, the author and the publisher of *Akagi*.

## Usage

```py
import mahjax

env = mahjax.make("transparent_4p")
```

or load the environment class directly:

```py
from mahjax.transparent_4p.config import TRANSPARENT
from mahjax.transparent_4p.env import MahjongTransparent

env = MahjongTransparent(round_mode="half", game_config=TRANSPARENT)
```

## Rules

`transparent_4p` is a 4-player table. Its rules are `red_4p`'s ([Red Mahjong](red_mahjong.md)) except for the following.

- **Transparent tiles:** of the four copies of each tile type, three are transparent and one is opaque. All players see a transparent tile in every place, also in the hand of another player. Only the holder sees an opaque tile in a hand. The code calls a transparent copy glass (`glass_hand`, `mahjax.common.glass`).
- **No red fives.** Double ron, pao, ippatsu, kan dora, ura dora and the special abortive draws stay.
- **No dead wall:** the dora and ura dora indicators and the replacement tiles after a kan come from the same shuffled wall.
- **End of a round:** an exhaustive draw when the rivers hold 70 tiles. A called tile is not in a river. A kan does not move this line, so a round has 70 draws from the wall and at most 4 replacement draws.
- **The last tile:** the 70th tile in the rivers can only be won on (houtei), not called.

## State, observation and actions

- The state has the fields of `red_4p` and five more: `players.opaque`, `players.river_opaque`, `players.meld_opaque`, `round_state.deck_opaque` and `round_state.last_draw_opaque`.
- There are 125 actions. The ids 0-86 have the meaning that they have in `red_4p`. A discard of a type (0-33), `PON` and the plain `CHI_*` take glass copies from the hand when the hand has them. `TSUMOGIRI` discards the drawn tile, glass or opaque. The ids of the red fives are never legal. The new ids take the opaque copy:

| Action | id |
| :--- | :--- |
| `DISCARD_OPAQUE + t`: discard the opaque copy of type `t` from the hand | 87-120 |
| `PON_OPAQUE`: a pon with the opaque copy and one glass copy | 121 |
| `CHI_L_OPAQUE`, `CHI_M_OPAQUE`, `CHI_R_OPAQUE`: a chi with the opaque copy of each of its two hand types that the hand holds | 122-124 |

An opaque id is legal only when it takes another copy than the plain id. A kan takes all copies of its type, so it has no opaque id.

- The observation has all keys of `red_4p` ([API](api.md#observation-envobserve)). `tiles_seen` also counts the glass tiles in the hands of the other players. Seven keys are new. Their seats are in the order of `scores`: me, right, across, left.

| Key | Shape | Type | Meaning |
| :--- | :---: | :--- | :--- |
| `glass_hand` | `(4, 34)` | `int8` | The glass copies of each type in each concealed hand, `[0, 3]`. Row 0 is what the others see of my hand. |
| `opaque_hand` | `(34,)` | `bool` | My hand holds the opaque copy of the type. |
| `opaque_count` | `(4,)` | `int8` | The opaque tiles in each concealed hand, `[0, 14]`: the tiles that the others do not see. |
| `opaque_seen` | `(34,)` | `bool` | I see the opaque copy of the type: in my hand, in a river, in a meld or as a dora indicator. |
| `river_opaque` | `(4, 24)` | `bool` | The discard in the river slot is the opaque copy. |
| `meld_opaque` | `(4, 4)` | `int8` | Bit `j`: the meld holds the opaque copy of its type `j` (a chi: its lowest type + `j`; a pon or a kan: `j = 0`). |
| `last_draw_opaque` | `()` | `bool` | `last_draw` is the opaque copy. |

- `env.observe_privileged` also gives `others_opaque` `(3, 34)`: the hands of the other players hold the opaque copy of the type.
- `mahjax.rule_based_player` plays this table with the 4-player heuristics. It does not use the glass tiles.
- The UI (`mahjax.ui`) plays this table; see [UI](ui.md).
