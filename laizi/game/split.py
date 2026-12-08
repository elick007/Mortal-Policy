# coding=utf-8
from functools import lru_cache

from laizi.game.DEF import GUI_CARD_ID, NORMAL_CARD_IDS


class Split:
    _INF = 99

    @staticmethod
    def get_hu_info(cards, gui_index=GUI_CARD_ID):
        if len(cards) < len(NORMAL_CARD_IDS) or len(cards) <= gui_index:
            return False
        total = sum(cards)
        if total % 3 != 2:
            return False

        gui_num = cards[gui_index]
        normal_counts = cards[:len(NORMAL_CARD_IDS)]
        if not isinstance(normal_counts, tuple):
            normal_counts = tuple(normal_counts)

        if Split._can_form_seven_pairs(normal_counts, gui_num):
            return True

        return Split._can_form_standard_hand(normal_counts, gui_num)

    @staticmethod
    def _can_form_seven_pairs(counts, gui_num):
        if sum(counts) + gui_num != 14:
            return False
        return sum(count % 2 for count in counts) <= gui_num

    @staticmethod
    def _can_form_standard_hand(counts, gui_num):
        suits = Split._split_suits(counts)
        meld_needs = [Split._min_gui_for_melds(suit) for suit in suits]
        total_meld_need = sum(meld_needs)
        if total_meld_need + 2 <= gui_num:
            return True
        for suit_index, suit in enumerate(suits):
            remaining_gui = gui_num - (total_meld_need - meld_needs[suit_index])
            if remaining_gui < 0:
                continue
            pair_need = Split._min_gui_for_pair_and_melds(suit)
            if pair_need < Split._INF and pair_need <= remaining_gui:
                return True
        return False

    @staticmethod
    def _split_suits(counts):
        if not isinstance(counts, tuple):
            counts = tuple(counts)
        return counts[:9], counts[9:18], counts[18:27]

    @staticmethod
    @lru_cache(maxsize=None)
    def _min_gui_for_melds(suit):
        first = next((index for index, count in enumerate(suit) if count > 0), -1)
        if first == -1:
            return 0

        best = Split._INF

        triplet_use = min(suit[first], 3)
        next_suit = list(suit)
        next_suit[first] -= triplet_use
        best = min(
            best,
            3 - triplet_use + Split._min_gui_for_melds(tuple(next_suit)),
        )

        for sequence_start in range(max(0, first - 2), min(first, 6) + 1):
            sequence = (sequence_start, sequence_start + 1, sequence_start + 2)
            need_gui = sum(1 for index in sequence if suit[index] == 0)
            next_suit = list(suit)
            for index in sequence:
                if next_suit[index] > 0:
                    next_suit[index] -= 1
            best = min(
                best,
                need_gui + Split._min_gui_for_melds(tuple(next_suit)),
            )

        return best

    @staticmethod
    @lru_cache(maxsize=None)
    def _min_gui_for_pair_and_melds(suit):
        best = Split._INF
        for index, count in enumerate(suit):
            if count <= 0:
                continue
            pair_use = min(count, 2)
            next_suit = list(suit)
            next_suit[index] -= pair_use
            best = min(
                best,
                2 - pair_use + Split._min_gui_for_melds(tuple(next_suit)),
            )
        return best

    @staticmethod
    def _can_form_melds(counts, gui_num):
        if (sum(counts) + gui_num) % 3 != 0:
            return False
        suits = Split._split_suits(counts)
        need = sum(Split._min_gui_for_melds(suit) for suit in suits)
        return gui_num >= need
