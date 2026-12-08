# coding=utf-8
import random

from laizi.game.DEF import MAX_HAND_CARD_NUM
from laizi.game.utils import AutoCleanCounter, init_deck


class MahjongDealer(object):
    """Dealer for two-player laizi mahjong."""

    def __init__(self, np_random=None, game_id="", reset_deck=True, initial_deck=None):
        self.np_random = np_random
        self.game_id = game_id
        if reset_deck:
            self.deck = init_deck(self.game_id)
            self.shuffle()
        else:
            self.deck = [c.copy() if hasattr(c, "copy") else c for c in initial_deck]
        self.table = []
        self.table_tile_counter = AutoCleanCounter()
        self.is_top_avail = False

    def load_state(self, state_dict):
        self.deck = state_dict["deck"].copy()
        self.table = state_dict["table"].copy()
        self.table_tile_counter = AutoCleanCounter(state_dict.get("table_tile_counter", {}))
        self.is_top_avail = state_dict["is_top_avail"]

    def get_state(self):
        return {
            "deck": self.deck.copy(),
            "table": self.table.copy(),
            "table_tile_counter": self.table_tile_counter.copy(),
            "is_top_avail": self.is_top_avail,
        }

    def get_table(self):
        return self.table

    def get_is_top_avail(self):
        return self.is_top_avail

    def set_table(self, table):
        self.table = table
        self.table_tile_counter = AutoCleanCounter()
        for card in self.table:
            self.table_tile_counter[card.get_card_id()] += 1

    def set_is_top_avail(self, is_top_avail):
        self.is_top_avail = is_top_avail

    def set_deck(self, lis):
        new_deck = []
        for cid in lis:
            idx = 0
            for card in self.deck:
                if card.get_card_id() == cid:
                    new_deck.append(card)
                    self.deck.pop(idx)
                    break
                idx += 1
        new_deck += self.deck
        self.deck = new_deck
        self.deck.reverse()

    def shuffle(self):
        if self.np_random is not None:
            self.np_random.shuffle(self.deck)
        else:
            random.shuffle(self.deck)

    def deal_cards(self, player, num):
        if len(self.deck) < num:
            return False
        for _ in range(num):
            assert len(player.hand) < MAX_HAND_CARD_NUM
            latest_card = self.deck.pop()
            latest_card.set_user_id(player.get_player_id())
            player.receive_card(latest_card)
        self.is_top_avail = False
        return True

    def push_table_top(self, card):
        self.table.append(card)
        self.table_tile_counter[card.get_card_id()] += 1
        self.is_top_avail = True

    def pop_table_top(self):
        if self.is_top_avail:
            assert len(self.table) > 0
            self.is_top_avail = False
            card = self.table.pop(-1)
            self.table_tile_counter[card.get_card_id()] -= 1
            return card
        return None

    def get_table_top(self):
        if self.is_top_avail:
            assert len(self.table) > 0
            return self.table[-1]
        return None
