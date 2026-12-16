from __future__ import annotations

import dataclasses
from typing import Any, Optional, Tuple

# The 順位点 (uma) of 1st, 2nd, ... place, in points.
Uma = Tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class GameConfig:
    """Which rules are in play. The defaults are Tenhou's.

    Start from the rules of an env (``mahjax.RED``, ``mahjax.NO_RED``, or a preset of
    ``mahjax.mahjong_4p.config``) and change what you need with
    ``dataclasses.replace(mahjax.RED, use_red_fives=False, uma=(30_000, 10_000, -10_000, -30_000))``,
    or build one from a config file with ``GameConfig(**table)``, whose lists become tuples.

    The fields are plain Python values (bools, ints, tuples), not traced values: the env holds one config
    and every function it compiles is built for that config. ``None`` takes the value of the table the
    game is played at (``state.constants``), where the 4-player and the 3-player tables differ.
    """

    # --- Tiles and dora ---
    use_red_fives: bool = True
    enable_ippatsu: bool = True
    enable_kan_dora: bool = True
    enable_ura_dora: bool = True
    # The indicator of an open or added kan turns over as soon as the kan stands, before the replacement
    # tile (即乗り); otherwise at the kanner's discard or next kan (後めくり). A closed kan's turns over
    # at once either way.
    kan_dora_at_once: bool = False

    # --- Wins and draws ---
    # Otherwise only the first player after the discarder wins (頭ハネ), and three rons are no abortive draw.
    allow_double_ron: bool = True
    # Nine terminals, four winds, four riichi, four kans by two or more players, and three rons (途中流局).
    enable_special_abortive_draw: bool = True
    enable_nagashi_mangan: bool = True
    # At an exhaustive draw, a wait on a tile the player holds all four of, the melds included, is no
    # tenpai (自己の手牌・副露牌でアガリ牌が消去されている場合). Otherwise only the concealed hand's copies
    # count, as on Tenhou: a single wait on the fourth tile of one's own pon is tenpai.
    tenpai_counts_melded_copies: bool = False
    # 7,700 (11,600 for the dealer: 30 fu 4 han, 60 fu 3 han) is paid as a mangan (切り上げ満貫).
    enable_kiriage_mangan: bool = False
    # 13 han and up is a yakuman; otherwise 11 han and up is a sanbaiman.
    enable_kazoe_yakuman: bool = True
    # The fu of the pair of the double wind (連風牌の雀頭): 4 counts the two winds, 2 counts it once.
    double_wind_pair_fu: int = 4

    # --- Pao (責任払い) ---
    # The player whose discard was called for the last of the sets that make big three dragons or big
    # four winds certain pays all of a tsumo and half of a ron. A closed kan counts among the sets, but
    # one that comes last makes nobody liable.
    enable_pao: bool = True
    # Four kans too: the player whose discard made the fourth kan, an open kan.
    pao_four_kans: bool = False
    # The liable player pays for the yakuman they made certain only, not for a second one; otherwise for
    # the whole win.
    pao_own_yakuman_only: bool = False
    # The liable player pays the honba, on a ron as on a tsumo. Otherwise the discarder pays it on a ron
    # and the liable player on a tsumo, but in a double yakuman everyone on a tsumo and the liable
    # player on a ron.
    pao_liable_pays_honba: bool = True

    # --- Calls ---
    # After a chi the tile at the other end of the sequence (筋) may be discarded; the called tile never.
    allow_suji_kuikae: bool = False

    # --- Riichi ---
    # The live-wall tiles needed after the declarer's draw: 1 forbids riichi with the houtei tile only,
    # 0 allows it then too.
    riichi_min_live_draws: Optional[int] = None
    # A player below 1,000 points may not declare riichi.
    riichi_needs_1000: bool = True

    # --- The game ---
    starting_points: Optional[int] = None
    # 返し (原点): the points the extra rounds wait for, and that a player needs to be 浮き.
    return_points: Optional[int] = None
    # The 順位点 of the places, in points; None leaves them to the env's ``order_points``.
    uma: Optional[Uma] = None
    # The 順位点 by how many players have ``return_points`` or more (浮き): row n for n players.
    uki_uma: Optional[Tuple[Uma, ...]] = None
    # Tied players share the 順位点 of their places; otherwise the seat order at the start ranks them.
    split_tied_uma: bool = False
    # A player below zero ends the game (トビ).
    bust_ends_game: bool = True
    # A dealer who keeps the deal at the last round while top ends the game (アガリやめ, テンパイやめ).
    enable_agari_yame: bool = True
    # With nobody at ``return_points`` when the last round ends, the game goes on (西入).
    enable_extra_rounds: bool = True
    # The riichi sticks still on the table at the end go to the top; otherwise they stay there (供託).
    leftover_sticks_to_top: bool = True

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            name = field.name
            value = _normalized(getattr(self, name))
            object.__setattr__(self, name, value)
            if name in _OPTIONAL_INTS:
                ok = value is None or _is_int(value)
            elif name in _INTS:
                ok = _is_int(value)
            elif name == "uma":
                ok = value is None or _is_uma(value)
            elif name == "uki_uma":
                ok = value is None or (isinstance(value, tuple) and all(_is_uma(row) for row in value))
            else:
                ok = isinstance(value, bool)
            if not ok:
                raise TypeError(
                    f"GameConfig.{name} must be a Python {_KINDS.get(name, 'bool')}, got {value!r} "
                    f"({type(value).__name__})"
                )


_INTS = frozenset({"double_wind_pair_fu"})
_OPTIONAL_INTS = frozenset({"riichi_min_live_draws", "starting_points", "return_points"})
_KINDS = {
    **{name: "int" for name in _INTS},
    **{name: "int or None" for name in _OPTIONAL_INTS},
    "uma": "tuple of ints or None",
    "uki_uma": "tuple of tuples of ints or None",
}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_uma(value: Any) -> bool:
    return isinstance(value, tuple) and all(_is_int(points) for points in value)


def _normalized(value: Any) -> Any:
    """Lists, as a config file gives them, become tuples, so that the config stays hashable."""
    if isinstance(value, (list, tuple)):
        return tuple(_normalized(item) for item in value)
    return value
