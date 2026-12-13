# Copyright 2025 The Mahjax Authors.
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

"""Action-space and state-decoding facade for the mahjong envs.

The UI never re-derives mahjong rules -- it only mirrors ``legal_action_mask``.
What it does need is a way to say "which action id is Riichi here" and "what
tiles does this meld word stand for". ``red_4p`` and ``no_red_4p`` share one
action space and state layout: ``no_red_4p`` is ``red_4p`` with the ``NO_RED``
preset, which deals no red fives and never offers nine terminals. The 3-player
``red_3p`` and ``no_red_3p`` are the same again with one more action, kita, and
no chi ever offered.

Tile ids are red-aware everywhere (0-33 types, 34/35/36 red fives); under
the ``no_red_*`` presets only 0-33 ever appear.

``transparent_4p`` (``mahjax.transparent_4p``) is the 4-player table with no red
fives, glass tiles and more actions: of the four copies of a type three are
glass, seen by everyone wherever they are, and one is opaque. Its discard
actions are the glass copy of a type (the tile id) and the opaque copy
(``OPAQUE_BASE`` + the tile id); its pon and chi have an opaque kind too. The
helpers below say which tiles of a hand, a river, a meld and the indicators
are glass.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np

ENV_IDS = ("red_4p", "no_red_4p", "red_3p", "no_red_3p", "transparent_4p")
NUM_TILE_TYPES = 34
NORTH = 30  # the tile a kita sets aside
RED_FIVE_TYPES = (4, 13, 22)  # 5m, 5p, 5s
RED_TILE_BASE = NUM_TILE_TYPES  # 34/35/36 are the red 5m/5p/5s

#: ``dora_indicator tile type -> dora tile type`` (the next tile in the cycle).
DORA_NEXT = np.array(
    [1, 2, 3, 4, 5, 6, 7, 8, 0]
    + [10, 11, 12, 13, 14, 15, 16, 17, 9]
    + [19, 20, 21, 22, 23, 24, 25, 26, 18]
    + [28, 29, 30, 27]
    + [32, 33, 31],
    dtype=np.int32,
)


def tile_type(tile: int) -> int:
    """Red-aware tile id -> 0-33 tile type."""
    tile = int(tile)
    if tile >= RED_TILE_BASE:
        return RED_FIVE_TYPES[tile - RED_TILE_BASE]
    return tile


def is_red(tile: int) -> bool:
    return int(tile) >= RED_TILE_BASE


def red_of(tile_type_: int) -> int:
    """0-33 tile type -> its red-five id, or the type itself when it has none."""
    tile_type_ = int(tile_type_)
    if tile_type_ in RED_FIVE_TYPES:
        return RED_TILE_BASE + RED_FIVE_TYPES.index(tile_type_)
    return tile_type_


def dora_of(indicator: int) -> int:
    """Dora indicator (red-aware id) -> the 0-33 tile type it points at."""
    return int(DORA_NEXT[tile_type(indicator)])


class Rules:
    """Per-env view of the action space plus state decoding helpers.

    Construct one per env id and keep it for the life of the match; it holds no
    mutable state.
    """

    def __init__(self, env_id: str) -> None:
        if env_id not in ENV_IDS:
            raise ValueError(f"Unknown env_id: {env_id}")
        from mahjax.common.action import Action as FourPlayerAction
        from mahjax.common.meld import Meld
        from mahjax.common.tile import BIT_GRAY, BIT_RIICHI, BIT_TSUMOGIRI, TILE_MASK
        from mahjax.mahjong_3p.action import Action as ThreePlayerAction
        from mahjax.transparent_4p.action import Action as TransparentAction

        # The 3-player ids are the 4-player ones plus KITA; the ids of the transparent table the
        # 4-player ones plus the opaque kinds.
        Action: Any = ThreePlayerAction if env_id.endswith("_3p") else FourPlayerAction
        if env_id == "transparent_4p":
            Action = TransparentAction

        self.env_id = env_id
        self.has_red = env_id.startswith("red_")
        #: Glass tiles (the transparent table).
        self.is_transparent = env_id == "transparent_4p"
        #: The discard of a type's opaque copy is this id plus the tile id (the transparent table only).
        self.OPAQUE_BASE: Optional[int] = int(Action.DISCARD_OPAQUE) if self.is_transparent else None
        #: Seats at the table. A wind lasts one round per seat.
        self.num_players: int = 3 if env_id.endswith("_3p") else 4
        #: The kita action, on the table that has one.
        self.KITA: Optional[int] = int(Action.KITA) if self.num_players == 3 else None
        self._Action = Action
        self._Meld = Meld
        self._river_bits = tuple(int(bits) for bits in (TILE_MASK, BIT_RIICHI, BIT_GRAY, BIT_TSUMOGIRI))

        # Discard action ids are exactly the tile ids, so this doubles as the
        # number of distinct tiles the env can name.
        self.n_tiles: int = 37
        self.kan_base: int = self.n_tiles

        self.TSUMOGIRI: int = int(Action.TSUMOGIRI)
        self.RIICHI: int = int(Action.RIICHI)
        self.TSUMO: int = int(Action.TSUMO)
        self.RON: int = int(Action.RON)
        self.PON: int = int(Action.PON)
        self.OPEN_KAN: int = int(Action.OPEN_KAN)
        self.PASS: int = int(Action.PASS)
        self.DUMMY: int = int(Action.DUMMY)
        self.NUM_ACTION: int = int(Action.NUM_ACTION)
        self.PON_RED: int = int(Action.PON_RED)
        self.KYUUSHU: int = int(Action.KYUUSHU)

        # (action id, index of the called tile inside the run, uses a red five)
        self.chi_actions = [
            (int(Action.CHI_L), 0, False),
            (int(Action.CHI_L_RED), 0, True),
            (int(Action.CHI_M), 1, False),
            (int(Action.CHI_M_RED), 1, True),
            (int(Action.CHI_R), 2, False),
            (int(Action.CHI_R_RED), 2, True),
        ]
        self.pon_actions = [self.PON, self.PON_RED]
        #: The pon and chi of the transparent table that take the opaque copy from the hand.
        self.opaque_calls: List[int] = []
        if self.is_transparent:
            self.chi_actions += [
                (int(Action.CHI_L_OPAQUE), 0, False),
                (int(Action.CHI_M_OPAQUE), 1, False),
                (int(Action.CHI_R_OPAQUE), 2, False),
            ]
            self.pon_actions.append(int(Action.PON_OPAQUE))
            self.opaque_calls = [int(Action.PON_OPAQUE)] + [
                int(a) for a in (Action.CHI_L_OPAQUE, Action.CHI_M_OPAQUE, Action.CHI_R_OPAQUE)
            ]
        self._chi_offset = {a: off for a, off, _ in self.chi_actions}
        self._chi_is_red = {a: red for a, _, red in self.chi_actions}

    # ------------------------------------------------------------------ env

    def make_env(self, round_mode: str) -> Any:
        """The env this UI always wants: stop at round end, share via DUMMY."""
        import mahjax
        from mahjax.core import EnvId

        return mahjax.make(cast(EnvId, self.env_id), round_mode=round_mode, round_end="confirm")

    # --------------------------------------------------------------- actions

    def is_discard(self, action: int) -> bool:
        """A discard from the hand: a tile id, or on the transparent table the opaque copy's id too."""
        return self.is_opaque_discard(action) or 0 <= int(action) < self.n_tiles

    def is_opaque_discard(self, action: int) -> bool:
        base = self.OPAQUE_BASE
        return base is not None and base <= int(action) < base + NUM_TILE_TYPES

    def discard_tile(self, action: int) -> int:
        """The tile id a discard action names."""
        return int(action) - int(self.OPAQUE_BASE or 0) if self.is_opaque_discard(action) else int(action)

    def is_opaque_call(self, action: int) -> bool:
        return int(action) in self.opaque_calls

    def is_kan(self, action: int) -> bool:
        return self.kan_base <= int(action) < self.TSUMOGIRI

    def kan_action(self, tile_type_: int) -> int:
        return self.kan_base + int(tile_type_)

    def kan_tile_type(self, action: int) -> int:
        return int(action) - self.kan_base

    def is_chi(self, action: int) -> bool:
        return int(action) in self._chi_offset

    def is_pon(self, action: int) -> bool:
        return int(action) in self.pon_actions

    def chi_tiles(self, action: int, target: int) -> List[int]:
        """The three tiles a chi action forms, with red fives where they apply."""
        offset = self._chi_offset[int(action)]
        base = tile_type(target)
        tiles = [base - offset, base - offset + 1, base - offset + 2]
        if self._chi_is_red.get(int(action)):
            tiles = [red_of(t) if t in RED_FIVE_TYPES else t for t in tiles]
        tiles[offset] = int(target)  # the called tile keeps its own identity
        return tiles

    def pon_tiles(self, action: int, target: int) -> List[int]:
        """The three tiles a pon action forms; index 2 is the called tile."""
        base = tile_type(target)
        tiles = [base, base, int(target)]
        if action == self.PON_RED and not is_red(target):
            tiles[0] = red_of(base)
        return tiles

    def open_kan_tiles(self, target: int) -> List[int]:
        base = tile_type(target)
        tiles = [base, base, base, int(target)]
        if base in RED_FIVE_TYPES and not is_red(target):
            tiles[0] = red_of(base)
        return tiles

    def closed_kan_tiles(self, tile_type_: int) -> List[int]:
        """A concealed/added kan consumes all four copies, red one included."""
        base = int(tile_type_)
        tiles = [base] * 4
        if base in RED_FIVE_TYPES:
            tiles[0] = red_of(base)
        return tiles

    def legal_actions(self, state: Any) -> List[int]:
        mask = np.asarray(state.legal_action_mask, dtype=bool)
        return [int(a) for a in np.flatnonzero(mask)]

    # ----------------------------------------------------------------- state

    def hand(self, state: Any, seat: int) -> np.ndarray:
        """Per-tile-id counts for one seat (length :attr:`n_tiles`)."""
        return np.asarray(state.players.hand_with_red[int(seat)], dtype=np.int32)

    def hand_tiles(self, state: Any, seat: int) -> List[int]:
        counts = self.hand(state, seat)
        tiles: List[int] = []
        for tile, n in enumerate(counts):
            tiles.extend([tile] * int(n))
        tiles.sort(key=lambda t: (tile_type(t), is_red(t)))
        return tiles

    def hand_count(self, state: Any, seat: int) -> int:
        return int(self.hand(state, seat).sum())

    def melds(self, state: Any, seat: int) -> List[Dict[str, Any]]:
        """Decode one seat's melds into ``{kind, tiles, called, from}`` dicts.

        ``called`` indexes into ``tiles`` (``None`` for a concealed kan) and
        ``from`` is the absolute seat the tile came from.
        """
        Meld = self._Meld
        seat = int(seat)
        n = int(state.players.meld_counts[seat])
        out: List[Dict[str, Any]] = []
        for i in range(n):
            word = state.players.melds[seat, i]
            if bool(Meld.is_empty(word)):
                continue
            action = int(Meld.action(word))
            target_type = int(Meld.target(word))
            src = int(Meld.src(word))
            if self.has_red and bool(Meld.is_target_red(word)):
                target = red_of(target_type)
            else:
                target = target_type
            from_seat = None if src == 0 else (seat + src) % self.num_players

            if bool(Meld.is_chi(word)):
                kind = "chi"
                tiles = self.chi_tiles(action, target)
                called = self._chi_offset[action]
            elif bool(Meld.is_pon(word)):
                kind = "pon"
                tiles = self.pon_tiles(action, target)
                called = 2
            elif bool(Meld.is_closed_kan(word)):
                kind = "kan_closed"
                tiles = self.closed_kan_tiles(target_type)
                called = None
                from_seat = None
            elif action == self.OPEN_KAN:
                kind = "kan_open"
                tiles = self.open_kan_tiles(target)
                called = 3
            else:  # added kan: the meld word replaced the pon it upgraded
                kind = "kan_added"
                tiles = self.closed_kan_tiles(target_type)
                if is_red(target):
                    tiles[0] = target
                called = 3
            meld: Dict[str, Any] = {"kind": kind, "tiles": tiles, "called": called, "from": from_seat}
            if self.is_transparent:
                meld["opaque"] = self._meld_opaque(state, seat, i, kind, target_type, from_seat)
            out.append(meld)
        return out

    def _meld_opaque(
        self, state: Any, seat: int, slot: int, kind: str, target_type: int, from_seat: Optional[int]
    ) -> List[bool]:
        """Which tiles of a meld (in the order of ``melds``' ``tiles``) are the opaque copy (the transparent table).

        ``meld_opaque`` has a bit per type of the meld: a chi's tiles are its run in order, so bit
        j is ``tiles[j]``. A pon or a kan has one type: the opaque copy is the called tile if the
        called discard was opaque (``river_opaque`` of the discarder), else one of the others
        (shown as the first: which copy of the hand it was is not recorded)."""
        bits = int(state.players.meld_opaque[seat, slot])
        n = 3 if kind in ("chi", "pon") else 4
        flags = [False] * n
        if kind == "chi":
            return [bool((bits >> j) & 1) for j in range(3)]
        if not bits & 1:
            return flags
        if kind == "kan_closed":
            flags[0] = True  # a face-down one of the four
        elif from_seat is not None and self._called_was_opaque(state, from_seat, target_type):
            flags[{"pon": 2, "kan_open": 3, "kan_added": 2}[kind]] = True
        else:
            flags[0] = True
        return flags

    def _called_was_opaque(self, state: Any, discarder: int, tile_type_: int) -> bool:
        """Whether the discard of ``tile_type_`` that a pon or an open kan took from ``discarder``'s
        river was the opaque copy (the transparent table). A type is ponned or kanned at most once a round."""
        from mahjax.common.tile import MT_MASK, MT_SHIFT

        tile, _, gray, _ = self._river_bits
        n = int(state.players.discard_counts[discarder])
        codes = np.asarray(state.players.river[discarder])[:n].tolist()
        flags = np.asarray(state.players.river_opaque[discarder])[:n].tolist()
        for code, flag in zip(codes, flags):
            meld_type = (code & int(MT_MASK)) >> int(MT_SHIFT)
            if code & gray and (code & tile) == tile_type_ and meld_type in (1, 2):  # pon, open kan
                return bool(flag)
        return False

    # ------------------------------------------------------------ glass (the transparent table)

    def hand_kinds(self, state: Any, seat: int) -> Tuple[List[int], List[bool]]:
        """The concealed hand as tile ids and, beside each, whether it is glass: the glass copies
        of a type first, then its opaque one (the transparent table; every tile is glass elsewhere)."""
        if not self.is_transparent:
            hand = self.hand_tiles(state, seat)
            return hand, [True] * len(hand)
        counts = self.hand(state, seat)
        held = np.asarray(state.players.opaque[int(seat)], dtype=bool)
        tiles: List[int] = []
        glass: List[bool] = []
        for t in range(NUM_TILE_TYPES):
            n = int(counts[t])
            o = int(bool(held[t])) if n else 0
            tiles += [t] * n
            glass += [True] * (n - o) + [False] * o
        return tiles, glass

    def drawn_is_glass(self, state: Any) -> bool:
        """Whether ``last_draw`` is a glass copy (the transparent table; always on the other tables)."""
        return not (self.is_transparent and bool(state.round_state.last_draw_opaque))

    def call_glass(self, state: Any, seat: int, action: int, tiles: List[int]) -> List[bool]:
        """The transparent table: beside each tile of a call option (``tiles`` as ``pon_tiles``, ``chi_tiles``,
        ``open_kan_tiles`` or ``closed_kan_tiles`` give them), whether it is glass: the called tile
        is of the kind its discard was; the copies from the hand are those the action takes, glass
        first, or the opaque copy first for an opaque kind (``mahjax.common.glass``). A self-kan takes
        every copy, one of them the opaque one (shown as the first)."""
        seat = int(seat)
        counts = self.hand(state, seat)
        held = np.asarray(state.players.opaque[seat], dtype=bool)
        opaque_first = self.is_opaque_call(action)
        target = int(state.round_state.target)
        discarder = int(state.round_state.last_player)
        called_glass = True
        if target >= 0 and discarder >= 0:
            river = self.river(state, discarder)
            called_glass = not (river and river[-1]["opaque"])

        def taken(tile_type_: int, n: int) -> List[bool]:
            glass, opaque = int(counts[tile_type_]) - int(held[tile_type_]), int(held[tile_type_])
            if opaque and (opaque_first or glass < n):
                return [False] + [True] * (n - 1)
            return [True] * n

        if self.is_pon(action):  # [hand, hand, called]
            return taken(tile_type(target), 2) + [called_glass]
        if self.is_chi(action):
            offset = self._chi_offset[int(action)]
            return [called_glass if j == offset else taken(tile_type(t), 1)[0] for j, t in enumerate(tiles)]
        if int(action) == self.OPEN_KAN:  # [hand, hand, hand, called]
            return taken(tile_type(target), 3) + [called_glass]
        return [False] + [True] * (len(tiles) - 1)

    def dora_glass(self, state: Any) -> List[Optional[bool]]:
        """Beside each dora indicator slot: whether the revealed indicator is glass (None: face
        down), on the transparent table; ``True`` for every revealed one elsewhere."""
        return self._indicator_glass(state, np.asarray(state.round_state.dora_indicators), 0)

    def ura_dora_glass(self, state: Any) -> List[Optional[bool]]:
        return self._indicator_glass(state, np.asarray(state.round_state.ura_dora_indicators), 1)

    def _indicator_glass(self, state: Any, indicators: np.ndarray, below: int) -> List[Optional[bool]]:
        from mahjax.mahjong_4p.constants import FIRST_DORA_INDICATOR_IX

        out: List[Optional[bool]] = []
        opaque = np.asarray(state.round_state.deck_opaque) if self.is_transparent else None
        for k, indicator in enumerate(indicators.tolist()):
            if int(indicator) < 0:
                out.append(None)
            elif opaque is None:
                out.append(True)
            else:
                out.append(not bool(opaque[FIRST_DORA_INDICATOR_IX - 2 * k - below]))
        return out

    def river_tiles(self, state: Any) -> int:
        """The tiles in the rivers, called ones left out: on the transparent table the round ends in an
        exhaustive draw at 70."""
        _, _, gray, _ = self._river_bits
        total = 0
        for seat in range(self.num_players):
            n = int(state.players.discard_counts[seat])
            total += sum(1 for code in np.asarray(state.players.river[seat])[:n].tolist() if not code & gray)
        return total

    def river(self, state: Any, seat: int) -> List[Dict[str, Any]]:
        """Decode one seat's discard pond in discard order.

        The bits are read with plain numpy: ``River.decode_river`` runs a JAX op
        per field, milliseconds a call on the host, and a replay makes the call
        for every seat of every frame.
        """
        seat = int(seat)
        n = int(state.players.discard_counts[seat])
        tile, riichi, gray, tsumogiri = self._river_bits
        opaque = (
            np.asarray(state.players.river_opaque[seat])[:n].tolist() if self.is_transparent else [False] * n
        )
        return [
            {
                "tile": code & tile,
                "riichi": bool(code & riichi),
                "called": bool(code & gray),
                "tsumogiri": bool(code & tsumogiri),
                "opaque": bool(is_opaque),
            }
            for code, is_opaque in zip(np.asarray(state.players.river[seat])[:n].tolist(), opaque)
        ]

    def last_discard(self, state: Any) -> Optional[Dict[str, int]]:
        """The most recent discard as ``{seat, index}``, or ``None``.

        ``round_state.target`` is not usable for this: it is set only while a
        claimant is being asked, and is cleared once the discard passes.
        """
        seat = int(state.round_state.last_player)
        if seat < 0:
            return None
        count = int(state.players.discard_counts[seat])
        if count <= 0:
            return None
        return {"seat": seat, "index": count - 1}

    def kita(self, state: Any, seat: int) -> int:
        """The norths this seat has set aside; none on a table without kita."""
        if self.KITA is None:
            return 0
        return int(state.players.kita[int(seat)])

    def riichi_state(self, state: Any, seat: int) -> str:
        seat = int(seat)
        if bool(state.players.riichi[seat]):
            return "accepted"
        if bool(state.players.riichi_declared[seat]):
            return "declared"
        return "none"

    def scores(self, state: Any) -> List[int]:
        """Points in the usual 25000-style units (the env stores hundreds)."""
        return [int(s) * 100 for s in np.asarray(state.round_state.score)]

    def rewards(self, state: Any) -> List[int]:
        return [int(round(float(r) * 100)) for r in np.asarray(state.rewards)]

    def pending_points(self, state: Any) -> List[int]:
        """Points owed by the rons of a window that is still open, in seat order."""
        return [int(round(float(r) * 100)) for r in np.asarray(state.pending_rewards)]

    def win_deltas(self, pre_state: Any, post_state: Any) -> List[int]:
        """The points one RON or TSUMO step moves, in seat order.

        A ron is paid when its window closes, all rons at once, so a ron that
        leaves others to answer only adds to ``pending_rewards``.
        """
        gained = (
            np.asarray(post_state.rewards)
            + np.asarray(post_state.pending_rewards)
            - np.asarray(pre_state.pending_rewards)
        )
        return [int(round(float(r) * 100)) for r in gained]

    def dora_indicators(self, state: Any) -> List[int]:
        return [int(t) for t in np.asarray(state.round_state.dora_indicators) if int(t) >= 0]

    def ura_dora_indicators(self, state: Any) -> List[int]:
        return [
            int(t) for t in np.asarray(state.round_state.ura_dora_indicators) if int(t) >= 0
        ]

    def remaining_draws(self, state: Any) -> int:
        rs = state.round_state
        return max(int(rs.next_deck_ix) - int(rs.last_deck_ix) + 1, 0)

    def drawn_tile(self, state: Any, seat: int) -> Optional[int]:
        """The tile this seat just drew, if it is theirs and still in hand.

        ``last_draw`` is cleared on discard and untouched by calls, so it only
        means something for the seat on turn.
        """
        if int(state.current_player) != int(seat):
            return None
        tile = int(state.round_state.last_draw)
        if tile < 0:
            return None
        if int(self.hand(state, seat)[tile]) <= 0:
            return None
        return tile

    def is_round_over(self, state: Any) -> bool:
        """True once the round is settled and only DUMMY sharing remains.

        Checked on the mask rather than on ``terminated_round`` because a double
        ron keeps ``terminated_round`` set while the second claimant is still
        being asked.
        """
        mask = np.asarray(state.legal_action_mask, dtype=bool)
        if bool(state.terminated):
            return True
        return bool(mask[self.DUMMY]) and int(mask.sum()) == 1

    def tenpai(self, state: Any) -> List[bool]:
        return [bool(x) for x in np.asarray(state.players.can_win).any(axis=-1)]

    def has_won(self, state: Any) -> List[bool]:
        return [bool(x) for x in np.asarray(state.players.has_won)]

    def is_triple_ron(self, state: Any) -> bool:
        """Whether a third ron on one discard is what voided this round.

        The env takes the first two wins back before it offers the abortive draw,
        so ``has_won`` is already clear by then. The third ron is still the last
        action in the round's history, and no other abortive draw follows a ron.
        """
        rs = state.round_state
        n = int(rs.round_step)
        return n > 0 and int(np.asarray(rs.action_history)[1, n - 1]) == self.RON

    def nagashi_mangan(self, state: Any) -> List[bool]:
        arr = getattr(state.players, "has_nagashi_mangan", None)
        if arr is None:
            return [False] * self.num_players
        return [bool(x) for x in np.asarray(arr)]


@lru_cache(maxsize=8)
def shared_env(env_id: str, round_mode: str) -> Any:
    """Envs are configuration only, so games of the same shape can share one.

    Sharing matters: ``jax.jit`` caches per callable, and a fresh env per game
    would re-trace ``step`` -- seconds of dead time at every new game.
    """
    return rules_for(env_id).make_env(round_mode)


@lru_cache(maxsize=8)
def shared_step_fn(env_id: str, round_mode: str) -> Any:
    """The traced ``step`` of :func:`shared_env`, shared by live games and replays."""
    import jax

    return jax.jit(shared_env(env_id, round_mode).step)


_CACHE: Dict[str, Rules] = {}


def rules_for(env_id: str) -> Rules:
    """Shared :class:`Rules` instance for an env id (they are immutable)."""
    if env_id not in _CACHE:
        _CACHE[env_id] = Rules(env_id)
    return _CACHE[env_id]


__all__ = [
    "ENV_IDS",
    "Rules",
    "shared_env",
    "shared_step_fn",
    "rules_for",
    "tile_type",
    "is_red",
    "red_of",
    "dora_of",
    "NORTH",
    "NUM_TILE_TYPES",
    "RED_TILE_BASE",
    "RED_FIVE_TYPES",
]
