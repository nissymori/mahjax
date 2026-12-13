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

from types import ModuleType
from typing import Any, ClassVar

from mahjax.common.env import MahjongEnv

from . import config, logic, observation
from .state import State as _State


class MahjongTransparent(MahjongEnv):
    """The shared env at the transparent table (``mahjax.transparent_4p``).

    The preset is Tenhou's rules without red fives; another ``game_config`` must also have no red
    fives, as the glass tiles are tracked per tile type."""

    State: ClassVar[type[Any]] = _State
    observation: ClassVar[ModuleType] = observation
    logic: ClassVar[ModuleType] = logic  # the opaque kinds
    RED = config.TRANSPARENT
    NO_RED = config.TRANSPARENT
    ID_SUFFIX = "transparent_4p"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.game_config.use_red_fives:
            raise ValueError("the transparent table has no red fives: pass a game_config with use_red_fives=False")

    @property
    def id(self) -> str:  # type: ignore[override]
        return "transparent_4p"
