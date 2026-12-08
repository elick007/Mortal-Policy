# coding=utf-8
import copy

from laizi.game.DEF import (
    GUI_CARD_ID,
    ActionType,
    get_suit_card_ids,
    normalize_que,
)
from laizi.game.utils import AutoCleanCounter


class MahjongAction:
    def __init__(self):
        self.action = ActionType.ActionTypeNull
        self.origin_actor_type = 0
        self.player_id = 1
        self.assist_card = []
        self.target_card = None
        self.action_str = None


class MahjongPlayer(object):

    def __init__(self, player_id, game_id="", dealer_id=0):
        self.player_id = player_id
        self.dealer_id = int(dealer_id)
        self.hand = []
        self.pile = []
        self.hidden_pile = []
        self.history_card = []
        self.history_card_ids = []
        self.history_action = []
        self.PLAYERS_NUM = 2
        self.dic_hand_id2card = dict()
        self.hand_tile_counter = AutoCleanCounter()
        self.is_wait = False
        self.wait_tile = list()
        self.dic_wait_tile = dict()
        self.wait_del_tile = []
        self.pass_hu_cnt = 0
        self.passed_hu_fan = -1  # -1: unrestricted; 0..4: discard/rob-kong Hu must exceed this fan.
        self.valid_act = dict()
        self.add_gong_card = None
        self.rob_gong_card = None
        self.is_rob_the_gong = False
        self.is_gonging = False
        self.out_with_replacement_tile = False
        self.discard_after_gong = False
        self.is_first_action = True
        self.is_sky_ready_hand = False
        self.game_id = game_id
        self.discard_only = False
        self.gong_mode = dict()
        self.non_scoring_gongs = set()
        self.last_drawn_card_id = None

        self.que = -1
        self.que_range = set()
        self.que_tile_counter = AutoCleanCounter()

    def get_state(self):
        dic = dict()
        dic["player_id"] = self.player_id
        dic["dealer_id"] = self.dealer_id
        dic["hand"] = self.hand.copy()
        dic["pile"] = [sub_pile.copy() for sub_pile in self.pile]
        dic["hidden_pile"] = [sub_pile.copy() for sub_pile in self.hidden_pile]
        dic["history_card"] = self.history_card.copy()
        dic["history_card_ids"] = self.history_card_ids.copy()
        dic["history_action"] = [copy.copy(action) for action in self.history_action]
        dic["hand_id2card"] = {
            card_id: self.dic_hand_id2card[card_id].copy()
            for card_id in self.dic_hand_id2card
        }
        dic["hand_tile_counter"] = self.hand_tile_counter.copy()
        dic["gong_mode"] = self.gong_mode.copy()
        dic["non_scoring_gongs"] = self.non_scoring_gongs.copy()
        dic["discard_after_gong"] = self.discard_after_gong
        dic["valid_act"] = copy.deepcopy(self.valid_act)
        dic["add_gong_card"] = self.add_gong_card
        dic["rob_gong_card"] = self.rob_gong_card
        dic["is_rob_the_gong"] = self.is_rob_the_gong
        dic["is_gonging"] = self.is_gonging
        dic["out_with_replacement_tile"] = self.out_with_replacement_tile
        dic["is_first_action"] = self.is_first_action
        dic["discard_only"] = self.discard_only
        dic["pass_hu_cnt"] = self.pass_hu_cnt
        dic["passed_hu_fan"] = self.passed_hu_fan
        dic["last_drawn_card_id"] = self.last_drawn_card_id
        dic["que"] = self.que
        return dic

    def load_state(self, dic):
        self.player_id = dic["player_id"]
        self.dealer_id = dic.get("dealer_id", 0)
        self.hand = dic["hand"].copy()
        self.pile = [sub_pile.copy() for sub_pile in dic["pile"]]
        self.hidden_pile = [sub_pile.copy() for sub_pile in dic.get("hidden_pile", [])]
        self.history_card = dic["history_card"].copy()
        self.history_card_ids = dic.get("history_card_ids")
        if self.history_card_ids is None:
            self.history_card_ids = [card.get_card_id() for card in self.history_card]
        else:
            self.history_card_ids = self.history_card_ids.copy()
        self.history_action = [copy.copy(action) for action in dic["history_action"]]
        self.dic_hand_id2card = {
            card_id: dic["hand_id2card"][card_id].copy()
            for card_id in dic["hand_id2card"]
        }
        self.hand_tile_counter = AutoCleanCounter(dic.get("hand_tile_counter", {}))
        if not self.hand_tile_counter:
            for card_id, runtime_ids in self.dic_hand_id2card.items():
                self.hand_tile_counter[card_id] = len(runtime_ids)
        self.gong_mode = dic.get("gong_mode", {}).copy()
        self.non_scoring_gongs = set(dic.get("non_scoring_gongs", ()))
        self.discard_after_gong = dic.get("discard_after_gong", False)
        self.add_gong_card = dic.get("add_gong_card")
        self.rob_gong_card = dic.get("rob_gong_card")
        self.is_rob_the_gong = dic.get("is_rob_the_gong", False)
        self.is_gonging = dic.get("is_gonging", False)
        self.out_with_replacement_tile = dic.get("out_with_replacement_tile", False)
        self.is_first_action = dic.get("is_first_action", True)
        self.discard_only = dic.get("discard_only", False)
        self.pass_hu_cnt = dic.get("pass_hu_cnt", 0)
        self.passed_hu_fan = dic.get("passed_hu_fan", -1)
        self.last_drawn_card_id = dic.get("last_drawn_card_id")
        self.que = -1
        self.que_range = set()
        self.que_tile_counter = AutoCleanCounter()
        if dic.get("que", -1) != -1:
            self.define_que(dic["que"])
        self.valid_act = copy.deepcopy(dic.get("valid_act", {}))

    def _add_hand_card(self, card, set_user=True):
        if set_user:
            card.set_user_id(self.player_id)
        self.hand.append(card)
        self.dic_hand_id2card.setdefault(card.get_card_id(), []).append(card.runtime_id)
        self.hand_tile_counter[card.get_card_id()] += 1
        if card.get_card_id() in self.que_range:
            self.que_tile_counter[card.get_card_id()] += 1

    def receive_card(self, card, set_user=True):
        self._add_hand_card(card, set_user=set_user)

    def _remove_hand_card(self, card):
        self.hand.pop(self.hand.index(card))
        runtime_ids = self.dic_hand_id2card[card.get_card_id()]
        runtime_ids.remove(card.runtime_id)
        if len(runtime_ids) == 0:
            del self.dic_hand_id2card[card.get_card_id()]
        self.hand_tile_counter[card.get_card_id()] -= 1
        if card.get_card_id() in self.que_range:
            self.que_tile_counter[card.get_card_id()] -= 1

    def get_hand_card_by_id(self, card_id):
        for card in self.hand:
            if card.get_card_id() == card_id:
                return card
        return None

    def get_hand_cards_by_id(self, card_id):
        return [card for card in self.hand if card.get_card_id() == card_id]

    def _take_hand_cards_by_id(self, card_id, count):
        cards = self.get_hand_cards_by_id(card_id)[:count]
        if len(cards) != count:
            raise ValueError(f"Player {self.player_id} does not hold {count} copies of {card_id}")
        for card in cards:
            self._remove_hand_card(card)
        return cards

    def set_player_id(self, player_id):
        self.player_id = player_id

    def get_player_id(self):
        return self.player_id

    def get_hand_str(self):
        return [c.get_str() for c in self.hand]

    def get_pile_str(self):
        return [[c.get_str() for c in s] for s in self.pile]

    def get_concealed_pile_str(self):
        return [[c.get_str() for c in s] for s in self.hidden_pile]

    def is_menqing(self):
        if self.pile:
            return False
        for _, mode in self.gong_mode.items():
            if mode != 0:
                return False
        return True

    def define_que(self, que):
        self.que = normalize_que(que)
        self.que_range = set(get_suit_card_ids(self.que))
        self.que_tile_counter = AutoCleanCounter()
        for card_id, count in self.hand_tile_counter.items():
            if card_id in self.que_range:
                self.que_tile_counter[card_id] = count
        self.valid_act = dict()

    def has_que_card(self):
        return bool(self.que_tile_counter)

    def get_playable_cards(self):
        if self.que == -1:
            return []
        if self.que_tile_counter:
            return sorted(self.que_tile_counter)
        return sorted(card_id for card_id in self.hand_tile_counter if card_id != GUI_CARD_ID)

    def get_playable_cards_after_removing(self, remove_card_id, remove_count):
        if self.que == -1:
            return []

        hand_tile_counter = AutoCleanCounter(self.hand_tile_counter)
        if remove_card_id is not None:
            if hand_tile_counter.get(remove_card_id, 0) < remove_count:
                return []
            hand_tile_counter[remove_card_id] -= remove_count

        que_cards = sorted(card_id for card_id in hand_tile_counter if card_id in self.que_range)
        if que_cards:
            return que_cards
        return sorted(card_id for card_id in hand_tile_counter if card_id != GUI_CARD_ID)

    def can_pong_card(self, card_id):
        if self.que == -1 or self.hand_tile_counter.get(card_id, 0) < 2:
            return False
        return any(
            tile != GUI_CARD_ID and count > (2 if tile == card_id else 0)
            for tile, count in self.hand_tile_counter.items()
        )

    def _record_passed_gongs(self):
        for action in (
            ActionType.ActionTypeGong,
            ActionType.ActionTypeAddGong,
        ):
            self.non_scoring_gongs.update(self.valid_act.get(action, ()))

    def play_card(self, dealer, card):
        action = MahjongAction()
        action.action = ActionType.ActionTypeDiscard
        action.origin_actor_type = 1
        action.player_id = self.player_id
        action.target_card = card
        self.history_action.append(action)
        self._record_passed_gongs()
        self._remove_hand_card(card)
        self.history_card.append(card)
        self.history_card_ids.append(card.get_card_id())
        dealer.push_table_top(card)
        self.discard_after_gong = self.is_gonging
        self.is_gonging = False
        self.last_drawn_card_id = None

    def play_card_id(self, dealer, card_id):
        if card_id == GUI_CARD_ID:
            raise ValueError("Laizi tile cannot be discarded")
        if self.que_tile_counter and card_id not in self.que_range:
            raise ValueError(f"Player {self.player_id} must discard que suit first")
        card = self.get_hand_card_by_id(card_id)
        if card is None:
            raise ValueError(f"Player {self.player_id} cannot discard missing card {card_id}")
        self.is_first_action = False
        self.play_card(dealer, card)
        self.valid_act = dict()
        self.discard_only = False

    def gong_card(self, dealer, gong_card_id):
        if gong_card_id == GUI_CARD_ID:
            raise ValueError("Laizi tile cannot be konged")
        if gong_card_id in self.que_range:
            raise ValueError("Que suit tile cannot be konged")

        action = MahjongAction()
        action.action = ActionType.ActionTypeGong
        action.origin_actor_type = 1
        action.player_id = self.player_id

        cards = self.get_hand_cards_by_id(gong_card_id)
        is_gong_after_pong = False
        if len(cards) == 1:
            action.action = ActionType.ActionTypeAddGong
            action.target_card = cards[0]
            self.add_gong_card = action.target_card
            for cur_pile in self.pile:
                if len(cur_pile) == 3 and all(c.get_card_id() == gong_card_id for c in cur_pile):
                    self._remove_hand_card(cards[0])
                    cur_pile.append(action.target_card)
                    is_gong_after_pong = True
                    break
            if is_gong_after_pong is False:
                raise ValueError(f"No exposed pong available for add kong {gong_card_id}")
            self.gong_mode[gong_card_id] = 2
        elif len(cards) == 3:
            top_card = dealer.get_table_top()
            if top_card is None or top_card.get_card_id() != gong_card_id:
                raise ValueError(f"Direct kong card {gong_card_id} does not match table card")
            last_card = dealer.pop_table_top()
            action.target_card = last_card
            action.assist_card = cards.copy()
            for card in cards:
                self._remove_hand_card(card)
            cards = cards + [last_card]
            self.pile.append(cards)
            self.gong_mode[gong_card_id] = 1
        else:
            raise ValueError(f"Illegal kong card count {len(cards)}")

        if is_gong_after_pong:
            action.assist_card = [action.target_card]
        self.history_action.append(action)
        self.valid_act = dict()
        self.is_first_action = False
        self.is_gonging = True
        self.discard_after_gong = False
        self.last_drawn_card_id = None

    def concealed_gong_card(self, gong_card_id):
        if gong_card_id == GUI_CARD_ID:
            raise ValueError("Laizi tile cannot be konged")
        if gong_card_id in self.que_range:
            raise ValueError("Que suit tile cannot be konged")

        cards = self.get_hand_cards_by_id(gong_card_id)
        if len(cards) != 4:
            raise ValueError("Concealed kong requires four matching hand tiles")

        action = MahjongAction()
        action.action = ActionType.ActionTypeConcealedGong
        action.origin_actor_type = 1
        action.player_id = self.player_id
        action.assist_card = cards.copy()
        action.target_card = action.assist_card[-1]
        self.hidden_pile.append(cards.copy())
        for card in cards:
            self._remove_hand_card(card)
        self.gong_mode[gong_card_id] = 0
        self.history_action.append(action)
        self.valid_act = dict()
        self.is_first_action = False
        self.is_gonging = True
        self.discard_after_gong = False
        self.last_drawn_card_id = None

    def pong_card(self, dealer, pong_card_id):
        if pong_card_id == GUI_CARD_ID:
            raise ValueError("Laizi tile cannot be ponged")
        if pong_card_id in self.que_range:
            raise ValueError("Que suit tile cannot be ponged")
        if not self.can_pong_card(pong_card_id):
            raise ValueError("Cannot pong without a discardable tile afterwards")

        top_card = dealer.get_table_top()
        if top_card is None or top_card.get_card_id() != pong_card_id:
            raise ValueError(f"Pong card {pong_card_id} does not match table card")
        last_card = dealer.pop_table_top()

        action = MahjongAction()
        action.action = ActionType.ActionTypePong
        action.origin_actor_type = 1
        action.player_id = self.player_id
        action.target_card = last_card
        cards = self._take_hand_cards_by_id(pong_card_id, 2)
        action.assist_card = cards.copy()
        cards.append(last_card)
        self._record_passed_gongs()
        self.pile.append(cards)
        self.history_action.append(action)
        self.valid_act = dict()
        self.discard_only = True
        self.discard_after_gong = False
        self.is_first_action = False
        self.passed_hu_fan = -1
        self.last_drawn_card_id = None

    def hu(self, dealer):
        if len(self.hand) % 3 == 2:
            if self.is_gonging is True:
                self.out_with_replacement_tile = True
            self.valid_act = dict()
            return
        card = dealer.pop_table_top() if self.rob_gong_card is None else self.rob_gong_card
        assert card is not None
        self.receive_card(card, set_user=False)
        self.valid_act = dict()

    def get_last_player(self):
        return (self.player_id + 1) % self.PLAYERS_NUM

    def get_next_player(self):
        return (self.player_id + 1) % self.PLAYERS_NUM

    def pass_response(self):
        if ActionType.ActionTypeHu in self.valid_act:
            self.pass_hu_cnt += 1
        assert ActionType.ActionTypePass in self.valid_act
        self._record_passed_gongs()
        self.valid_act = dict()
        self.rob_gong_card = None

    def draw_card(self, dealer):
        dealer_ret = dealer.deal_cards(self, 1)
        self.valid_act = dict()
        if dealer_ret:
            self.passed_hu_fan = -1
            self.last_drawn_card_id = self.hand[-1].get_card_id()
        if dealer_ret and self.is_wait:
            self.wait_del_tile = [self.hand[-1].get_card_id()]
        return dealer_ret

    def get_last_kong_card(self):
        gong_actions = {
            ActionType.ActionTypeGong,
            ActionType.ActionTypeConcealedGong,
            ActionType.ActionTypeAddGong,
        }
        for action in reversed(self.history_action):
            if action.action in gong_actions:
                return action.target_card
        return None

    def cancel_kong_score(self, card):
        """Cancel the payment for a kong without removing any physical tile."""
        assert card is not None
        self.non_scoring_gongs.add(card.get_card_id())

    def remove_kong(self, card):
        assert card is not None
        for pile_set in self.pile + self.hidden_pile:
            if card in pile_set:
                pile_set.pop(pile_set.index(card))
                break
        self.gong_mode.pop(card.get_card_id(), None)
        self.non_scoring_gongs.discard(card.get_card_id())
