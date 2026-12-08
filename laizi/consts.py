# coding=utf-8
"""Dimension constants for Two-Player Laizi Mahjong Mortal-Policy (Compact 36-action space)."""
from laizi.game.DEF import ALL_CARD_IDS, ActionLabelRange

NUM_TILES: int = len(ALL_CARD_IDS)                 # 28 (0..26 normal + 27 laizi)
ACTION_SPACE: int = ActionLabelRange.ACTION_VALID  # 36
INITIAL_WALL_TILES: int = 85                       # 112 - 14 - 13
DISCARD_HISTORY_LENGTH: int = 46                   # max discards per player
GLOBAL_ACTION_HISTORY_LENGTH: int = 2
OBS_CHANNELS: int = 169


def obs_shape(version: int = 4):
    return (OBS_CHANNELS, NUM_TILES)
