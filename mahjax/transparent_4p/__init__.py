"""The transparent table, 4 players: the env, its state, its actions and the table constants the
state carries. It is inspired by Washizu mahjong (鷲巣麻雀) of the manga *Akagi*. The rules are
Tenhou's without red fives (``mahjax.common``), with two changes:

- Transparent tiles. Of the four copies of each tile type, three are transparent (the code calls
  them glass) and one is opaque. Every player sees a glass tile wherever it is, in another
  player's hand too; an opaque tile in a hand only its holder sees (``mahjax.common.glass``). When
  a hand holds both kinds of a type, the action says which kind leaves it (``action.Action``).
- No dead wall. The tiles come from a hole in the table (the wall, shuffled); the dora, kan dora
  and ura dora indicators and the replacement tiles after a kan also come from it. The round ends
  in an exhaustive draw when the rivers hold 70 tiles (a called tile is not in a river), whatever
  the kans. That is the 70th draw from the wall that is not a replacement after a kan: the haitei
  line does not move with a kan (``KAN_MOVES_HAITEI``). The 70th tile in the rivers can only be
  won on (houtei), not called, as Tenhou's last discard.
"""

# The version of these rules on top of ``mahjax.__version__``; put both in a run's name
# (e.g. ``mx0.3.5tr1``). Raise it when a change to this package changes what the game plays.
VARIANT = "tr1"
