# coding=utf-8
from laizi.game.DEF import ActionType, QUE_OPTIONS
from laizi.game.judger import MahjongJudger as Judger


class MahjongRound(object):

    PHASE_DEFINE_QUE = "define_que"
    PHASE_PLAY = "play"

    def __init__(self, game_id="", dealer_id=0):
        assert dealer_id in (0, 1)
        self.dealer_id = int(dealer_id)
        self.current_player = self.dealer_id
        self.phase = self.PHASE_DEFINE_QUE
        self.is_over = False
        self.winner = None
        self.is_self_drawn = False
        self.lis_pid_order = []
        self.pending_kan_select = None  # None | ActionTypeConcealedGong | ActionTypeAddGong
        self.action_recorder = []  # list of (actor_pid, action_type, card_or_que_id)
        self.game_id = game_id

    def dump_state(self):
        return {
            "dealer_id": self.dealer_id,
            "current_player": self.current_player,
            "phase": self.phase,
            "is_over": self.is_over,
            "winner": self.winner,
            "is_self_drawn": self.is_self_drawn,
            "pid_order": self.lis_pid_order.copy(),
            "pending_kan_select": self.pending_kan_select,
            "action_recorder": self.action_recorder.copy(),
        }

    def load_state(self, state_dic):
        self.dealer_id = state_dic.get("dealer_id", 0)
        self.current_player = state_dic["current_player"]
        self.phase = state_dic.get("phase", self.PHASE_PLAY)
        self.is_over = state_dic["is_over"]
        self.winner = state_dic["winner"]
        self.is_self_drawn = state_dic.get("is_self_drawn", False)
        self.lis_pid_order = state_dic.get("pid_order", []).copy()
        self.pending_kan_select = state_dic.get("pending_kan_select", None)
        self.action_recorder = state_dic.get("action_recorder", []).copy()

    def init_pid_order(self, lis_pid_order):
        assert isinstance(lis_pid_order, list)
        self.lis_pid_order = lis_pid_order

    @staticmethod
    def _next_player(player_id):
        return (player_id + 1) % 2

    @staticmethod
    def _all_players_defined_que(players):
        return players[0].que != -1 and players[1].que != -1

    @staticmethod
    def _visible_que(players, viewer_id):
        p0_que = players[0].que
        p1_que = players[1].que
        if p0_que != -1 and p1_que != -1:
            return {0: p0_que, 1: p1_que}
        if viewer_id == 0:
            return {0: p0_que, 1: -1}
        return {0: -1, 1: p1_que}

    def _advance_define_que(self, players):
        if self._all_players_defined_que(players):
            self.phase = self.PHASE_PLAY
            self.current_player = self.dealer_id
            return
        self.current_player = self._next_player(self.current_player)
        while players[self.current_player].que != -1:
            self.current_player = self._next_player(self.current_player)

    def _advance_after_pass(self, players, dealer):
        player = players[self.current_player]
        had_rob_gong_card = player.rob_gong_card is not None
        player.pass_response()

        if self.current_player in self.lis_pid_order:
            cur_index = self.lis_pid_order.index(self.current_player)
            if cur_index + 1 < len(self.lis_pid_order):
                self.current_player = self.lis_pid_order[cur_index + 1]
                if had_rob_gong_card and len(players[self.current_player].valid_act) == 0:
                    self.lis_pid_order = []
                    return players[self.current_player].draw_card(dealer)
                return True

        self.lis_pid_order = []
        return player.draw_card(dealer)

    def proceed_round(self, players, dealer, action_key, action_val):
        if isinstance(action_key, tuple):
            action_key, action_val = action_key
        if self.is_over:
            return False

        actor = self.current_player

        if self.phase == self.PHASE_DEFINE_QUE:
            if action_key != ActionType.ActionTypeDefineQue:
                raise ValueError("Players must define que before normal play")
            players[actor].define_que(action_val)
            self.action_recorder.append((actor, ActionType.ActionTypeDefineQue, players[actor].que))
            self._advance_define_que(players)
            return True

        if self.phase != self.PHASE_PLAY or not self._all_players_defined_que(players):
            raise ValueError("All players must define que before normal play")

        player = players[actor]
        # Capture action context card before mutating board state
        if action_key == ActionType.ActionTypePass and action_val is None:
            ctx_card = player.rob_gong_card if player.rob_gong_card is not None else dealer.get_table_top()
            recorded_val = ctx_card.get_card_id() if ctx_card is not None else None
        elif action_key == ActionType.ActionTypeHu and action_val is None:
            if len(player.hand) % 3 == 2:
                recorded_val = player.hand[-1].get_card_id()
            else:
                recorded_val = player.valid_act.get(ActionType.ActionTypeHu)
        else:
            recorded_val = action_val

        if (
            action_key
            in (
                ActionType.ActionTypeDiscard,
                ActionType.ActionTypePass,
                ActionType.ActionTypeGong,
                ActionType.ActionTypeConcealedGong,
                ActionType.ActionTypeAddGong,
            )
            and ActionType.ActionTypeHu in player.valid_act
        ):
            extra_card_id = None if len(player.hand) % 3 == 2 else player.valid_act[ActionType.ActionTypeHu]
            fan = Judger.get_hu_fan(
                player,
                extra_card_id,
                deck_empty=not dealer.deck,
                after_kong=players[self._next_player(actor)].discard_after_gong,
                rob_kong=player.rob_gong_card is not None,
                include_self_drawn_fan=False,
            )
            player.passed_hu_fan = max(player.passed_hu_fan, fan)

        dealer_ret = True
        if action_key == ActionType.ActionTypePass:
            dealer_ret = self._advance_after_pass(players, dealer)

        elif action_key == ActionType.ActionTypeGong:
            for p in players:
                p.is_first_action = False
            players[actor].gong_card(dealer, action_val)
            dealer_ret = players[actor].draw_card(dealer)

        elif action_key == ActionType.ActionTypeConcealedGong:
            players[actor].concealed_gong_card(action_val)
            dealer_ret = players[actor].draw_card(dealer)

        elif action_key == ActionType.ActionTypeAddGong:
            for p in players:
                p.is_first_action = False
            players[actor].gong_card(dealer, action_val)
            self.lis_pid_order = Judger.is_rob_gong_card(players, actor, self.game_id)
            if len(self.lis_pid_order) > 0:
                self.current_player = self.lis_pid_order[0]
            else:
                dealer_ret = players[actor].draw_card(dealer)

        elif action_key == ActionType.ActionTypePong:
            for p in players:
                p.is_first_action = False
            players[actor].pong_card(dealer, action_val)

        elif action_key == ActionType.ActionTypeDiscard:
            players[actor].play_card_id(dealer, action_val)
            assert len(players[actor].hand) % 3 == 1
            card_to_use = dealer.get_table_top()
            self.lis_pid_order = Judger.is_target_card(
                players,
                actor,
                card_to_use,
                self.game_id,
                can_pg=len(dealer.deck) > 0,
            )

            if len(self.lis_pid_order) > 0:
                self.current_player = self.lis_pid_order[0]
            else:
                next_player = players[actor].get_next_player()
                self.current_player = next_player
                dealer_ret = players[self.current_player].draw_card(dealer)

        elif action_key == ActionType.ActionTypeHu:
            if ActionType.ActionTypeHu not in player.valid_act:
                raise ValueError("Hu is not a legal action")
            self.is_self_drawn = len(players[actor].hand) % 3 == 2
            if players[actor].rob_gong_card is not None:
                players[players[actor].rob_gong_card.get_user_id()].remove_kong(
                    players[actor].rob_gong_card
                )
                players[actor].is_rob_the_gong = True
                self.is_self_drawn = False
            else:
                opponent = players[1 - actor]
                if not self.is_self_drawn and opponent.discard_after_gong:
                    opponent.cancel_kong_score(opponent.get_last_kong_card())
            players[actor].hu(dealer)
            self.is_over = True
            self.winner = actor

        else:
            raise ValueError(f"Unknown mahjong_laizi action: {action_key}")

        self.action_recorder.append((actor, action_key, recorded_val))

        if dealer_ret is False:
            self.is_over = True
            self.winner = None
            return False
        return True

    def _build_turn_actions(self, players, dealer, player_id):
        player = players[player_id]
        actions = {}
        if self.is_over or player_id != self.current_player:
            return actions

        if self.phase == self.PHASE_DEFINE_QUE:
            if player.que == -1:
                actions[ActionType.ActionTypeDefineQue] = QUE_OPTIONS.copy()
            player.valid_act = actions
            return actions

        can_gong = len(dealer.deck) > 0
        if len(player.hand) % 3 == 2:
            if len(player.valid_act) == 0:
                is_hu = False
                is_add_gong = False
                is_concealed_gong = False
                add_gong_card_ids = None
                concealed_gong_card_ids = None
                if player.discard_only is False:
                    is_hu = Judger.judge_hu(player, self.game_id)
                    if can_gong:
                        is_add_gong, add_gong_card_ids = Judger.judge_add_gong(player, self.game_id)
                        is_concealed_gong, concealed_gong_card_ids = Judger.judge_concealed_gong(
                            player, self.game_id
                        )
                if is_hu:
                    actions[ActionType.ActionTypeHu] = player.hand[-1].get_card_id()
                if is_concealed_gong:
                    actions[ActionType.ActionTypeConcealedGong] = concealed_gong_card_ids
                if is_add_gong:
                    actions[ActionType.ActionTypeAddGong] = add_gong_card_ids
                play_cards = player.get_playable_cards()
                if play_cards:
                    actions[ActionType.ActionTypeDiscard] = play_cards
                player.valid_act = actions
                return actions

            if ActionType.ActionTypeConcealedGong in player.valid_act:
                if not can_gong:
                    player.valid_act.pop(ActionType.ActionTypeConcealedGong)
                else:
                    is_concealed_gong, concealed_gong_card_ids = Judger.judge_concealed_gong(
                        player, self.game_id
                    )
                    if is_concealed_gong is False:
                        player.valid_act.pop(ActionType.ActionTypeConcealedGong)
                    else:
                        player.valid_act[ActionType.ActionTypeConcealedGong] = concealed_gong_card_ids
            if ActionType.ActionTypeAddGong in player.valid_act:
                if not can_gong:
                    player.valid_act.pop(ActionType.ActionTypeAddGong)
                else:
                    is_add_gong, add_gong_card_ids = Judger.judge_add_gong(player, self.game_id)
                    if is_add_gong is False:
                        player.valid_act.pop(ActionType.ActionTypeAddGong)
                    else:
                        player.valid_act[ActionType.ActionTypeAddGong] = add_gong_card_ids
            if ActionType.ActionTypeDiscard in player.valid_act:
                player.valid_act[ActionType.ActionTypeDiscard] = player.get_playable_cards()
            return player.valid_act

        return player.valid_act

    def get_state(self, players, dealer, player_id=None, light=False):
        if player_id is None:
            player_id = self.current_player
        valid_actions = self._build_turn_actions(players, dealer, player_id)
        valid_act = list(valid_actions.keys())

        state = {}
        state["valid_act"] = valid_act
        state["phase"] = self.phase
        state["dealer"] = self.dealer_id
        state["pending_kan_select"] = self.pending_kan_select
        state["passed_hu_fan"] = players[player_id].passed_hu_fan

        if ActionType.ActionTypeDefineQue in valid_actions:
            state["que_options"] = valid_actions[ActionType.ActionTypeDefineQue]
        if ActionType.ActionTypeDiscard in valid_actions:
            state["play_cards"] = valid_actions[ActionType.ActionTypeDiscard]
        if ActionType.ActionTypePong in valid_actions:
            state["pong_cards"] = valid_actions[ActionType.ActionTypePong]
        if ActionType.ActionTypeGong in valid_actions:
            state["gong_cards"] = valid_actions[ActionType.ActionTypeGong]
        if ActionType.ActionTypeConcealedGong in valid_actions:
            state["concealed_gong_cards"] = valid_actions[ActionType.ActionTypeConcealedGong]
        if ActionType.ActionTypeAddGong in valid_actions:
            state["add_gong_cards"] = valid_actions[ActionType.ActionTypeAddGong]

        if light:
            p0, p1 = players[0], players[1]
            state["player"] = player_id
            state["players_pile"] = {0: p0.pile, 1: p1.pile}
            state["players_hidden_pile"] = {0: p0.hidden_pile, 1: p1.hidden_pile}
            state["history_card_ids"] = {0: p0.history_card_ids, 1: p1.history_card_ids}
            state["hand_tile_counter"] = players[player_id].hand_tile_counter
            state["que"] = self._visible_que(players, player_id)
            state["is_over"] = self.is_over
            state["winner"] = self.winner
            return state

        state["table"] = dealer.table
        state["table_tile_counter"] = dealer.table_tile_counter
        state["deck"] = dealer.deck
        state["player"] = player_id
        state["current_hand"] = players[player_id].hand
        state["players_hand"] = {p.player_id: p.hand for p in players}
        state["players_hand_id2card"] = {p.player_id: p.dic_hand_id2card for p in players}
        state["players_pile"] = {p.player_id: p.pile for p in players}
        state["players_hidden_pile"] = {p.player_id: p.hidden_pile for p in players}
        state["players_gong_mode"] = {p.player_id: p.gong_mode for p in players}
        state["players_non_scoring_gongs"] = {p.player_id: p.non_scoring_gongs for p in players}
        state["players_discard_after_gong"] = {p.player_id: p.discard_after_gong for p in players}
        state["history_cards"] = {p.player_id: p.history_card for p in players}
        state["history_card_ids"] = {p.player_id: p.history_card_ids for p in players}
        state["history_action"] = {p.player_id: p.history_action for p in players}
        state["hand_tile_counter"] = players[player_id].hand_tile_counter
        state["que_tile_counter"] = players[player_id].que_tile_counter
        state["que"] = self._visible_que(players, player_id)
        state["que_revealed"] = self._all_players_defined_que(players)
        state["is_over"] = self.is_over
        state["winner"] = self.winner
        state["is_self_drawn"] = self.is_self_drawn
        state["is_wait"] = False
        state["is_rob_the_gong"] = players[player_id].is_rob_the_gong
        state["out_with_replacement_tile"] = players[player_id].out_with_replacement_tile
        state["is_sky_ready_hand"] = False
        state["is_first_action"] = players[player_id].is_first_action
        state["players_wait"] = {p.player_id: False for p in players}
        return state
