# coding=utf-8
from copy import deepcopy

import numpy as np

from laizi.game.DEF import (
    ActionLabelRange,
    ActionType,
    decode_action,
)
from laizi.game.dealer import MahjongDealer as Dealer
from laizi.game.judger import MahjongJudger as Judger
from laizi.game.player import MahjongPlayer as Player
from laizi.game.round import MahjongRound as Round


class MahjongGame(object):

    def __init__(self, allow_step_back=False, game_id="", light_state=True):
        self.num_players = 2
        self.allow_step_back = allow_step_back
        self.np_random = np.random.RandomState()
        self.dealer = None
        self.judger = Judger()
        self.players = list()
        self.round = None
        self.history = list()
        self.winner = None
        self.beg_card_num = 13
        self.game_id = game_id
        self.cur_state = None
        self.initial_deck = None
        self.light_state = light_state
        self.dealer_id = 0

    def init_game(self, reset_deck=True, initial_deck=None, return_deck=False, dealer_id=0):
        assert dealer_id in (0, 1)
        self.dealer_id = int(dealer_id)
        self.dealer = Dealer(
            np_random=self.np_random,
            game_id=self.game_id,
            reset_deck=reset_deck,
            initial_deck=initial_deck,
        )
        saved_deck = [c.copy() for c in self.dealer.deck]
        self.initial_deck = saved_deck
        self.judger = Judger()
        self.players = [
            Player(i, game_id=self.game_id, dealer_id=self.dealer_id)
            for i in range(self.num_players)
        ]
        self.round = Round(game_id=self.game_id, dealer_id=self.dealer_id)

        deal_order = [self.dealer_id, 1 - self.dealer_id]
        for pid in deal_order:
            deal_ret = self.dealer.deal_cards(self.players[pid], self.beg_card_num)
            if deal_ret is False:
                raise RuntimeError("Failed to deal initial mahjong_laizi hand")

        self.history = []
        self.dealer.deal_cards(self.players[self.dealer_id], 1)
        # Keep dealer's turn-1 last_drawn_card_id unset (None) so channel 159 matches
        # offline replays, where opening hands are sorted and the 14th tile is unknown.
        state = self.round.get_state(self.players, self.dealer, light=self.light_state)
        self.cur_state = state
        if return_deck:
            return state, self.round.current_player, saved_deck
        return state, self.round.current_player

    def step(self, action_key, action_val=None):
        if self.allow_step_back:
            hist_dealer = deepcopy(self.dealer)
            hist_round = deepcopy(self.round)
            hist_players = deepcopy(self.players)
            self.history.append((hist_dealer, hist_players, hist_round))

        if isinstance(action_key, (int, np.integer)) and action_val is None:
            action_id = int(action_key)
            cur_state = self.round.get_state(self.players, self.dealer, light=self.light_state)

            if self.round.pending_kan_select is not None:
                if not (ActionLabelRange.ACTION_DISCARD_BEG <= action_id <= ActionLabelRange.ACTION_DISCARD_END):
                    raise ValueError(
                        f"Expected kan-select tile action in [{ActionLabelRange.ACTION_DISCARD_BEG}, "
                        f"{ActionLabelRange.ACTION_DISCARD_END}], got {action_id}"
                    )
                tile_id = action_id - ActionLabelRange.ACTION_DISCARD_BEG
                kan_type = self.round.pending_kan_select
                self.round.pending_kan_select = None
                self.round.proceed_round(self.players, self.dealer, kan_type, tile_id)
                state = self.round.get_state(self.players, self.dealer, light=self.light_state)
                self.cur_state = state
                return state, self.round.current_player

            act_type, act_val = decode_action(action_id)
            if act_type == ActionType.ActionTypePong:
                cands = cur_state.get("pong_cards") or []
                if not cands:
                    raise ValueError("Pong is not legal in current state")
                act_val = cands[0]
            elif act_type == ActionType.ActionTypeGong:
                cands = cur_state.get("gong_cards") or []
                if not cands:
                    raise ValueError("Direct kong is not legal in current state")
                act_val = cands[0]
            elif act_type == ActionType.ActionTypeConcealedGong:
                cands = cur_state.get("concealed_gong_cards") or []
                if not cands:
                    raise ValueError("Concealed kong is not legal in current state")
                if len(cands) > 1:
                    self.round.pending_kan_select = ActionType.ActionTypeConcealedGong
                    state = self.round.get_state(self.players, self.dealer, light=self.light_state)
                    self.cur_state = state
                    return state, self.round.current_player
                act_val = cands[0]
            elif act_type == ActionType.ActionTypeAddGong:
                cands = cur_state.get("add_gong_cards") or []
                if not cands:
                    raise ValueError("Add kong is not legal in current state")
                if len(cands) > 1:
                    self.round.pending_kan_select = ActionType.ActionTypeAddGong
                    state = self.round.get_state(self.players, self.dealer, light=self.light_state)
                    self.cur_state = state
                    return state, self.round.current_player
                act_val = cands[0]

            self.round.proceed_round(self.players, self.dealer, act_type, act_val)
            state = self.round.get_state(self.players, self.dealer, light=self.light_state)
            self.cur_state = state
            return state, self.round.current_player

        if isinstance(action_key, tuple):
            action_key, action_val = action_key

        self.round.pending_kan_select = None
        self.round.proceed_round(self.players, self.dealer, action_key, action_val)
        state = self.round.get_state(self.players, self.dealer, light=self.light_state)
        self.cur_state = state
        return state, self.round.current_player

    def step_back(self):
        if not self.history:
            return False
        self.dealer, self.players, self.round = self.history.pop()
        self.cur_state = self.round.get_state(self.players, self.dealer, light=self.light_state)
        return True

    def get_state(self, player_id=None):
        return self.round.get_state(self.players, self.dealer, player_id, light=self.light_state)

    def get_payoffs(self):
        if self.round is None or not self.round.is_over:
            return [0, 0]
        is_over, _, payoffs = self.judger.judge_game(self)
        return payoffs if is_over else [0, 0]

    @staticmethod
    def get_legal_actions(state, game_id=""):
        dic_ret = dict()
        for key in state["valid_act"]:
            if key == ActionType.ActionTypeDefineQue:
                dic_ret[key] = state["que_options"]
            elif key == ActionType.ActionTypeDiscard:
                dic_ret[key] = state["play_cards"]
            elif key == ActionType.ActionTypePong:
                dic_ret[key] = state["pong_cards"]
            elif key == ActionType.ActionTypeGong:
                dic_ret[key] = state["gong_cards"]
            elif key == ActionType.ActionTypeConcealedGong:
                dic_ret[key] = state["concealed_gong_cards"]
            elif key == ActionType.ActionTypeAddGong:
                dic_ret[key] = state["add_gong_cards"]
            elif key in [ActionType.ActionTypeHu, ActionType.ActionTypePass]:
                dic_ret[key] = 1
            else:
                raise ValueError(f"Unknown mahjong_laizi action type: {key}")
        return dic_ret

    @staticmethod
    def get_action_num():
        return ActionLabelRange.ACTION_VALID

    @staticmethod
    def get_num_actions():
        return ActionLabelRange.ACTION_VALID

    def get_player_num(self):
        return self.num_players

    def get_num_players(self):
        return self.num_players

    def get_player_id(self):
        return self.round.current_player

    def is_over(self, state=None):
        if state is None:
            state = (
                self.cur_state
                if self.cur_state is not None
                else self.round.get_state(self.players, self.dealer, light=self.light_state)
            )
        self.winner = state["winner"]
        return state["is_over"]

    def is_self_drawn(self):
        return self.round.is_self_drawn
