# coding=utf-8
from collections import Counter

from laizi.game.DEF import (
    ALL_CARD_IDS,
    BAMBOO_CARD_IDS,
    CHARACTERS_CARD_IDS,
    DOTS_CARD_IDS,
    GUI_CARD_ID,
)
from laizi.game.card import MahjongCard as Card


card_decoding_dict = {}
for card_id in CHARACTERS_CARD_IDS:
    card_decoding_dict[card_id] = f"characters-{card_id + 1}"
for card_id in DOTS_CARD_IDS:
    card_decoding_dict[card_id] = f"dots-{card_id - 9 + 1}"
for card_id in BAMBOO_CARD_IDS:
    card_decoding_dict[card_id] = f"bamboo-{card_id - 18 + 1}"
card_decoding_dict[GUI_CARD_ID] = "laizi-gui"
card_runtime_info = {
    card_id: tuple(card_decoding_dict[card_id].split("-"))
    for card_id in ALL_CARD_IDS
}


class AutoCleanCounter(Counter):
    def __setitem__(self, key, value):
        if value <= 0:
            if key in self:
                del self[key]
        else:
            super().__setitem__(key, value)


def encode_raw_laizi_card(raw_card) -> int:
    """Convert raw [suit_code, rank] from laizi_data JSON into tile_id in 0..27.

    Raw suit_code:
        1 -> characters (0..8)
        2 -> dots       (9..17)
        3 -> bamboo     (18..26)
        5 -> laizi gui  (27, [5, 1])
    """
    suit_code, rank = int(raw_card[0]), int(raw_card[1])
    if suit_code == 5:
        return GUI_CARD_ID
    if suit_code in (1, 2, 3) and 1 <= rank <= 9:
        return (suit_code - 1) * 9 + (rank - 1)
    raise ValueError(f"Unknown raw laizi card: {raw_card!r}")


def init_deck(game_id=""):
    """Initialize a 112-tile laizi deck: 27 normal tiles * 4 + 4 gui tiles."""
    deck = []
    runtime_id = 0
    for card_id in ALL_CARD_IDS:
        card_type, card_trait = card_runtime_info[card_id]
        for _ in range(4):
            card = Card(runtime_id=runtime_id, card_id=card_id)
            card.type = card_type
            card.trait = card_trait
            deck.append(card)
            runtime_id += 1
    return deck
