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

from mahjax.common.action import Action as _Action


class Action(_Action):
    """The 4-player action ids (0-86, the same meaning), then the opaque kinds.

    A hand holds glass and opaque copies (``mahjax.common.glass``). The 4-player ids that take a
    copy from the hand take a glass one first:

        0-33     discard a glass copy of the type from the hand (not the drawn tile)
        34-36    the red fives: never legal (no red fives on this table)
        71       TSUMOGIRI: discard the drawn tile, of whichever kind
        75, 78-83  PON, CHI_*: the copies from the hand are glass where the hand has enough;
                 PON_RED and CHI_*_RED are never legal

    and the opaque kinds:

        87-120   DISCARD_OPAQUE + t: discard the opaque copy of type t from the hand (not the
                 drawn tile: that one is TSUMOGIRI)
        121      PON_OPAQUE: a pon with the opaque copy and one glass copy from the hand
        122-124  CHI_L_OPAQUE, CHI_M_OPAQUE, CHI_R_OPAQUE: a chi with the opaque copy of each of
                 its two hand types that the hand holds

    An opaque kind is legal only where it takes another copy than the plain id would: a pon with
    two glass copies and the opaque one in the hand, a chi where the hand holds both kinds of one
    of the two types. A kan takes every copy, so it has no kinds.
    """

    DISCARD_OPAQUE = 87
    PON_OPAQUE = 121
    CHI_L_OPAQUE = 122
    CHI_M_OPAQUE = 123
    CHI_R_OPAQUE = 124
    NUM_ACTION = 125
