"""The rule preset of the transparent table: Tenhou's 4-player rules without red fives (double ron,
pao, ippatsu, kan dora, ura dora and the special abortive draws stay)."""

from __future__ import annotations

from mahjax.common.config import GameConfig

TRANSPARENT = GameConfig(use_red_fives=False)
