"""Rule presets of the 4-player game: whole ``GameConfig`` values to start from.

``RED`` (``TENHOU``) and ``NO_RED`` are the rules of ``red_4p`` and ``no_red_4p``.
The others are examples of what ``GameConfig`` can express, after the rules that some Japanese
professional leagues publish. They are not official, and where a rule book is silent or MahJax cannot
play a rule, they say what they assume.

Each preset sets every field, so that it reads as a rule sheet. Change what you need:
``dataclasses.replace(RED, enable_ippatsu=False)``.
"""

from __future__ import annotations

from mahjax.common.config import GameConfig

# Tenhou (天鳳): red fives, double ron, the special abortive draws, pao, nagashi mangan, counted
# yakuman, the riichi needs four tiles left and 1,000 points; bust, agari-yame, 西入, the sticks left
# to the top. 25,000 to start and 30,000 to return; no uma unless the env is given order_points.
# ``None`` is the table's own value, so that ``GameConfig()`` is this preset.
TENHOU = GameConfig(
    use_red_fives=True,
    enable_ippatsu=True,
    enable_kan_dora=True,
    enable_ura_dora=True,
    kan_dora_at_once=False,
    allow_double_ron=True,
    enable_special_abortive_draw=True,
    enable_nagashi_mangan=True,
    tenpai_counts_melded_copies=False,
    enable_kiriage_mangan=False,
    enable_kazoe_yakuman=True,
    double_wind_pair_fu=4,
    enable_pao=True,
    pao_four_kans=False,
    pao_own_yakuman_only=False,
    pao_liable_pays_honba=True,
    allow_suji_kuikae=False,
    riichi_min_live_draws=None,  # the table's: 4
    riichi_needs_1000=True,
    starting_points=None,  # the table's: 25,000
    return_points=None,  # the table's: 30,000
    uma=None,
    uki_uma=None,
    split_tied_uma=False,
    bust_ends_game=True,
    enable_agari_yame=True,
    enable_extra_rounds=True,
    leftover_sticks_to_top=True,
)

# The rules of ``no_red_4p``: Tenhou's without red fives, and without double ron, pao and the special
# abortive draws too. Not the rules of Tenhou's rooms without red fives, which change only the red fives.
NO_RED = GameConfig(
    use_red_fives=False,
    enable_ippatsu=True,
    enable_kan_dora=True,
    enable_ura_dora=True,
    kan_dora_at_once=False,
    allow_double_ron=False,
    enable_special_abortive_draw=False,
    enable_nagashi_mangan=True,
    tenpai_counts_melded_copies=False,
    enable_kiriage_mangan=False,
    enable_kazoe_yakuman=True,
    double_wind_pair_fu=4,
    enable_pao=False,
    pao_four_kans=False,
    pao_own_yakuman_only=False,
    pao_liable_pays_honba=True,
    allow_suji_kuikae=False,
    riichi_min_live_draws=None,  # the table's: 4
    riichi_needs_1000=True,
    starting_points=None,  # the table's: 25,000
    return_points=None,  # the table's: 30,000
    uma=None,
    uki_uma=None,
    split_tied_uma=False,
    bust_ends_game=True,
    enable_agari_yame=True,
    enable_extra_rounds=True,
    leftover_sticks_to_top=True,
)

# 日本プロ麻雀連盟 公式ルール (the Japan Professional Mahjong League). No red fives, no ippatsu, ura dora
# or kan dora; one winner per discard (アガリは上家優先) and no abortive draw (途中流局なし). Pao for big
# three dragons, big four winds and four kans, with the league's split and honba. 30 fu 4 han is 7,700;
# 11 han and up a sanbaiman; the pair of the double wind 2 fu. Riichi with no draw of one's own left,
# not with the houtei tile. No bust, no アガリやめ, no 西入; the sticks left at the end are 供託.
# 30,000 to start and to return, and the 順位点 follow how many players end at 30,000 or more (浮き).
# Not in the rule's text, from the league's practice: no nagashi mangan, only the called tile is
# 喰い替え, 30,000 exactly is 浮き and nobody 浮き pays as two, riichi below 1,000 points (no bust), and
# as at a real table, a wait whose four tiles are all in the player's hand and melds is no tenpai.
RENMEI = GameConfig(
    use_red_fives=False,
    enable_ippatsu=False,
    enable_kan_dora=False,
    enable_ura_dora=False,
    kan_dora_at_once=False,
    allow_double_ron=False,
    enable_special_abortive_draw=False,
    enable_nagashi_mangan=False,
    tenpai_counts_melded_copies=True,
    enable_kiriage_mangan=False,
    enable_kazoe_yakuman=False,
    double_wind_pair_fu=2,
    enable_pao=True,
    pao_four_kans=True,
    pao_own_yakuman_only=True,
    pao_liable_pays_honba=False,
    allow_suji_kuikae=True,
    riichi_min_live_draws=1,
    riichi_needs_1000=False,
    starting_points=30_000,
    return_points=30_000,
    uma=None,
    uki_uma=(
        (8_000, 4_000, -4_000, -8_000),  # nobody 浮き (4人沈み)
        (12_000, -1_000, -3_000, -8_000),
        (8_000, 4_000, -4_000, -8_000),
        (8_000, 3_000, 1_000, -12_000),
        (0, 0, 0, 0),  # four at 30,000 exactly, who share the places
    ),
    split_tied_uma=True,
    bust_ends_game=False,
    enable_agari_yame=False,
    enable_extra_rounds=False,
    leftover_sticks_to_top=False,
)

# 最高位戦日本プロ麻雀協会 (最高位戦競技規定, 2024-12-05; https://saikouisen.com/about/rules/). No red fives;
# ippatsu, ura dora, kan dora and kan ura, the indicator of every kan turned over once the kan stands.
# One winner per discard (頭ハネ), no abortive draw, no pao; 30 fu 4 han is a mangan, 11 han and up a
# sanbaiman. 喰い替え forbids the two tiles that make a set with the two shown (現物 and 筋). Riichi with
# no draw of one's own left, not with the houtei tile; the sticks left at the end are 供託. A wait whose
# four tiles are all in the player's hand and melds is no tenpai (第52条6(3)). The game ends when the
# deal leaves South 4. 30,000 to start and to return, 10-30 uma, no oka.
# Not in the rule's text: no nagashi mangan, the pair of the double wind 2 fu (the leagues' comparison
# table), tied players share their uma, riichi below 1,000 points (no bust).
SAIKOUISEN = GameConfig(
    use_red_fives=False,
    enable_ippatsu=True,
    enable_kan_dora=True,
    enable_ura_dora=True,
    kan_dora_at_once=True,
    allow_double_ron=False,
    enable_special_abortive_draw=False,
    enable_nagashi_mangan=False,
    tenpai_counts_melded_copies=True,
    enable_kiriage_mangan=True,
    enable_kazoe_yakuman=False,
    double_wind_pair_fu=2,
    enable_pao=False,
    pao_four_kans=False,
    pao_own_yakuman_only=False,
    pao_liable_pays_honba=True,
    allow_suji_kuikae=False,
    riichi_min_live_draws=1,
    riichi_needs_1000=False,
    starting_points=30_000,
    return_points=30_000,
    uma=(30_000, 10_000, -10_000, -30_000),
    uki_uma=None,
    split_tied_uma=True,
    bust_ends_game=False,
    enable_agari_yame=False,
    enable_extra_rounds=False,
    leftover_sticks_to_top=False,
)

# 日本プロ麻雀協会 公式ルール and 競技規定 (https://npm2001.com/about/rule/, /about/regulations/). No red fives; ippatsu, kan dora and ura
# dora (kan ura too), the kan's indicator turned over once the kan stands. One winner per discard (上家),
# no abortive draw, no nagashi mangan, no pao; 7,700 and 11,600 are a mangan; the pair of the double
# wind 2 fu; no 喰い替え. Riichi at any time, with no draw of one's own left. The dealer keeps the deal
# on a win or tenpai, also at South 4; the game goes on below zero; the sticks left at the end are 供託.
# A wait whose four tiles are all in the player's hand and melds is no tenpai (競技規定 第17条ハ).
# 25,000 to start and 30,000 to return, uma +50 +10 -10 -30 (the oka in the 50), tied players share.
# Not in the rule's text: no 数え役満 (the leagues' comparison table), riichi below 1,000 points.
KYOUKAI = GameConfig(
    use_red_fives=False,
    enable_ippatsu=True,
    enable_kan_dora=True,
    enable_ura_dora=True,
    kan_dora_at_once=True,
    allow_double_ron=False,
    enable_special_abortive_draw=False,
    enable_nagashi_mangan=False,
    tenpai_counts_melded_copies=True,
    enable_kiriage_mangan=True,
    enable_kazoe_yakuman=False,
    double_wind_pair_fu=2,
    enable_pao=False,
    pao_four_kans=False,
    pao_own_yakuman_only=False,
    pao_liable_pays_honba=True,
    allow_suji_kuikae=False,
    riichi_min_live_draws=0,
    riichi_needs_1000=False,
    starting_points=25_000,
    return_points=30_000,
    uma=(50_000, 10_000, -10_000, -30_000),
    uki_uma=None,
    split_tied_uma=True,
    bust_ends_game=False,
    enable_agari_yame=False,
    enable_extra_rounds=False,
    leftover_sticks_to_top=False,
)

# Mリーグ 公式戦ルール (https://m-league.jp/about/). Red fives, one of each suit; ippatsu, ura dora, kan dora
# and kan ura, the kan's indicator turned over as soon as the kan is shown. One winner per discard (頭ハネ),
# no abortive draw (途中流局はない), four kans a round at most. Pao for big three dragons, big four winds and
# four kans: the liable player pays for the yakuman they made certain, and the honba (積み場は鳴かせた者が
# 負担する). The rule book counts the 2 han of 場ゾロ in: its 30符6翻 is 30 fu 4 han, a mangan (切り上げ満貫),
# as is 60 fu 3 han, and 11 han and up is a sanbaiman. The pair of the double wind is 2 fu; no 喰い替え.
# Riichi with no draw of one's own left, not with the haitei tile. A wait whose four tiles are all the
# player's own, the melds included, is no tenpai. The dealer keeps the deal on a win or tenpai, also at
# South 4 (no アガリやめ); East and South only; no bust; the sticks left at the end go to the top.
# 25,000 to start and 30,000 to return, uma +50 +10 -10 -30 (the oka in the 50); tied players share,
# and the one nearest the 起家 takes the remainder.
# Not in the rule's text: no nagashi mangan (not among its yaku), riichi below 1,000 points (no bust).
MLEAGUE = GameConfig(
    use_red_fives=True,
    enable_ippatsu=True,
    enable_kan_dora=True,
    enable_ura_dora=True,
    kan_dora_at_once=True,
    allow_double_ron=False,
    enable_special_abortive_draw=False,
    enable_nagashi_mangan=False,
    tenpai_counts_melded_copies=True,
    enable_kiriage_mangan=True,
    enable_kazoe_yakuman=False,
    double_wind_pair_fu=2,
    enable_pao=True,
    pao_four_kans=True,
    pao_own_yakuman_only=True,
    pao_liable_pays_honba=True,
    allow_suji_kuikae=False,
    riichi_min_live_draws=1,
    riichi_needs_1000=False,
    starting_points=25_000,
    return_points=30_000,
    uma=(50_000, 10_000, -10_000, -30_000),
    uki_uma=None,
    split_tied_uma=True,
    bust_ends_game=False,
    enable_agari_yame=False,
    enable_extra_rounds=False,
    leftover_sticks_to_top=True,
)

RED = TENHOU
