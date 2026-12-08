# coding=utf-8
"""Judger for two-player laizi mahjong."""
from functools import lru_cache

from laizi.game.DEF import (
    ALL_CARD_IDS,
    GUI_CARD_ID,
    ActionType,
    get_suit,
)
from laizi.game.split import Split
from laizi.game.utils import card_runtime_info


@lru_cache(maxsize=65536)
def judge_hu_from_counts(counts_tuple, suit_mask):
    total = sum(counts_tuple)
    if total % 3 != 2:
        return False
    if suit_mask == 0b111:
        return False
    return bool(Split.get_hu_info(counts_tuple, GUI_CARD_ID))


class MahjongJudger(object):
    """Determine legal reactions and hu conditions."""

    def __init__(self):
        pass

    @staticmethod
    def _card_id(card):
        return card.get_card_id() if hasattr(card, "get_card_id") else card

    @staticmethod
    def _count_hand_list(player):
        counts = [0] * len(ALL_CARD_IDS)
        for card_id, count in player.hand_tile_counter.items():
            counts[card_id] = count
        return counts

    @staticmethod
    def _count_hand_tuple(player):
        return tuple(MahjongJudger._count_hand_list(player))

    @staticmethod
    def _suit_mask(player, extra_card_id=None, counts=None):
        if counts is None:
            counts = MahjongJudger._count_hand_list(player)
        suit_mask = (
            int(any(counts[:9]))
            | (int(any(counts[9:18])) << 1)
            | (int(any(counts[18:27])) << 2)
        )
        if extra_card_id is not None and extra_card_id != GUI_CARD_ID:
            suit_mask |= 1 << (extra_card_id // 9)
        for pile in (player.pile, player.hidden_pile):
            for meld in pile:
                if meld:
                    card_id = MahjongJudger._card_id(meld[0])
                    if card_id != GUI_CARD_ID:
                        suit_mask |= 1 << (card_id // 9)
        return suit_mask

    def judge_game(self, game):
        if not game.round.is_over:
            return False, -1, [0, 0]
        if game.round.winner is None:
            tenpai_tiles = [
                MahjongJudger.get_tenpai_tiles(
                    game.players[pid],
                    game.game_id,
                    include_exhausted_tiles=True,
                )
                for pid in range(len(game.players))
            ]
            tenpai_flags = [len(tiles) > 0 for tiles in tenpai_tiles]
            payoffs = MahjongJudger.get_draw_kong_payoffs(game, tenpai_flags)
            if tenpai_flags[0] != tenpai_flags[1]:
                winner_pid = 0 if tenpai_flags[0] else 1
                loser_pid = 1 - winner_pid
                score = MahjongJudger.get_draw_tenpai_base_score(
                    game,
                    winner_pid,
                    tenpai_tiles[winner_pid],
                )
                payoffs[winner_pid] += score
                payoffs[loser_pid] -= score
                return True, winner_pid, payoffs
            return True, -1, payoffs

        from laizi.game.calculate_fan import calculate_fan

        winner = game.round.winner
        if getattr(game, "light_state", False):
            state = game.round.get_state(game.players, game.dealer, winner)
        else:
            state = (
                game.cur_state
                if game.cur_state is not None
                else game.round.get_state(game.players, game.dealer)
            )
        score, _, _, _ = calculate_fan(state, winner, game.game_id)
        payoffs = [0, 0]
        payoffs[winner] = score
        payoffs[1 - winner] = -score
        return True, winner, payoffs

    @staticmethod
    def is_tenpai(player, game_id=""):
        return len(MahjongJudger.get_tenpai_tiles(player, game_id)) > 0

    @staticmethod
    def get_tenpai_tiles(player, game_id="", include_exhausted_tiles=False):
        if len(player.hand) % 3 != 1 or player.has_que_card():
            return []
        counts = MahjongJudger._count_hand_list(player)
        base_suit_mask = MahjongJudger._suit_mask(player, counts=counts)
        tenpai_tiles = []
        for extra_card_id in ALL_CARD_IDS:
            if extra_card_id in player.que_range:
                continue
            if not include_exhausted_tiles:
                used = counts[extra_card_id]
                for pile in (player.pile, player.hidden_pile):
                    for pile_set in pile:
                        if pile_set and MahjongJudger._card_id(pile_set[0]) == extra_card_id:
                            used += len(pile_set)
                if used >= 4:
                    continue
            counts[extra_card_id] += 1
            suit_mask = (
                base_suit_mask
                if extra_card_id == GUI_CARD_ID
                else (base_suit_mask | (1 << (extra_card_id // 9)))
            )
            if judge_hu_from_counts(tuple(counts), suit_mask):
                tenpai_tiles.append(extra_card_id)
            counts[extra_card_id] -= 1
        return tenpai_tiles

    @staticmethod
    def get_draw_kong_payoffs(game, tenpai_flags):
        from laizi.game.calculate_fan import get_kong_score

        state = game.round.get_state(game.players, game.dealer)
        payoffs = [0, 0]
        for pid, is_tenpai in enumerate(tenpai_flags):
            if not is_tenpai:
                continue
            score = get_kong_score(state, pid)
            payoffs[pid] += score
            payoffs[1 - pid] -= score
        return payoffs

    @staticmethod
    def get_draw_tenpai_base_score(game, player_id, tenpai_tiles=None):
        from laizi.game.calculate_fan import calculate_fan

        if tenpai_tiles is None:
            tenpai_tiles = MahjongJudger.get_tenpai_tiles(
                game.players[player_id],
                game.game_id,
                include_exhausted_tiles=True,
            )
        if len(tenpai_tiles) == 0:
            return 0

        base_state = game.round.get_state(game.players, game.dealer, player_id)
        max_base_score = 0
        for extra_card_id in tenpai_tiles:
            state = MahjongJudger.get_state_with_extra_card(base_state, player_id, extra_card_id)
            _, _, _, score_info = calculate_fan(
                state,
                player_id,
                game.game_id,
                include_context_fan=False,
            )
            max_base_score = max(max_base_score, score_info["base_score"])
        return max_base_score

    @staticmethod
    def get_state_with_extra_card(base_state, player_id, extra_card_id):
        from laizi.game.card import MahjongCard

        state = base_state.copy()
        players_hand = {
            pid: hand.copy()
            for pid, hand in base_state["players_hand"].items()
        }
        players_hand_id2card = {
            pid: {
                card_id: runtime_ids.copy()
                for card_id, runtime_ids in hand_id2card.items()
            }
            for pid, hand_id2card in base_state.get("players_hand_id2card", {}).items()
        }
        extra_card = MahjongCard(runtime_id=-1, card_id=extra_card_id, user_id=player_id)
        extra_card.type, extra_card.trait = card_runtime_info[extra_card_id]

        players_hand[player_id] = players_hand[player_id] + [extra_card]
        player_hand_id2card = players_hand_id2card.setdefault(player_id, {})
        player_hand_id2card[extra_card_id] = player_hand_id2card.get(extra_card_id, []) + [extra_card.runtime_id]
        state["players_hand"] = players_hand
        state["players_hand_id2card"] = players_hand_id2card
        state["current_hand"] = players_hand[player_id]
        state["winner"] = player_id
        state["is_over"] = True
        state["is_self_drawn"] = True
        state["is_rob_the_gong"] = False
        state["out_with_replacement_tile"] = False
        state["is_first_action"] = False
        return state

    @staticmethod
    def judge_add_gong(player, game_id=""):
        if not player.pile:
            return False, None
        add_gong_card_id = []
        for to_gong_cid in player.dic_hand_id2card:
            if to_gong_cid == GUI_CARD_ID or to_gong_cid in player.que_range:
                continue
            for cur_pile in player.pile:
                if len(cur_pile) == 3 and all(card.get_card_id() == to_gong_cid for card in cur_pile):
                    add_gong_card_id.append(to_gong_cid)
                    player.add_gong_card = player.get_hand_card_by_id(to_gong_cid)
                    break
        if len(add_gong_card_id) > 0:
            return True, add_gong_card_id
        return False, None

    @staticmethod
    def judge_concealed_gong(player, game_id=""):
        gong_card_id = []
        for card_id in player.dic_hand_id2card:
            if card_id == GUI_CARD_ID or card_id in player.que_range:
                continue
            if len(player.dic_hand_id2card[card_id]) == 4:
                gong_card_id.append(card_id)
        if len(gong_card_id) > 0:
            return True, gong_card_id
        return False, gong_card_id

    @staticmethod
    def judge_hu(player, game_id=""):
        if player.que != -1 and player.has_que_card():
            return False
        counts_tuple = MahjongJudger._count_hand_tuple(player)
        suit_mask = MahjongJudger._suit_mask(player, counts=counts_tuple)
        return judge_hu_from_counts(counts_tuple, suit_mask)

    @staticmethod
    def judge_hu_with_extra_card(player, extra_card_id, game_id=""):
        if extra_card_id in player.que_range:
            return False
        if player.que != -1 and player.has_que_card():
            return False
        counts = MahjongJudger._count_hand_list(player)
        counts[extra_card_id] += 1
        counts_tuple = tuple(counts)
        suit_mask = MahjongJudger._suit_mask(player, counts=counts_tuple)
        return judge_hu_from_counts(counts_tuple, suit_mask)

    @staticmethod
    def get_hu_fan(
        player,
        extra_card_id=None,
        *,
        deck_empty=False,
        after_kong=False,
        rob_kong=False,
        include_self_drawn_fan=True,
    ):
        """Score a prospective win without changing tiles or action state."""
        from laizi.game.calculate_fan import calculate_fan

        pid = player.player_id
        opponent = 1 - pid
        self_drawn = extra_card_id is None
        hand = player.hand if self_drawn else player.hand + [extra_card_id]
        state = {
            "players_hand": {pid: hand, opponent: []},
            "players_pile": {pid: player.pile, opponent: []},
            "players_hidden_pile": {pid: player.hidden_pile, opponent: []},
            "players_gong_mode": {pid: player.gong_mode, opponent: {}},
            "players_discard_after_gong": {opponent: after_kong},
            "deck": [] if deck_empty else [None],
            "winner": pid,
            "dealer": getattr(player, "dealer_id", 0),
            "is_self_drawn": self_drawn,
            "is_first_action": player.is_first_action,
            "out_with_replacement_tile": self_drawn and player.is_gonging,
            "is_rob_the_gong": rob_kong,
        }
        _, fan_names, fan_scores, score_info = calculate_fan(state, pid)
        if self_drawn and not include_self_drawn_fan:
            return min(
                4,
                sum(value for name, value in zip(fan_names, fan_scores) if name != "ZIMO"),
            )
        return score_info["fan"]

    @staticmethod
    def can_hu_with_extra_card(player, extra_card_id, game_id="", **context):
        if not MahjongJudger.judge_hu_with_extra_card(player, extra_card_id, game_id):
            return False
        fan = MahjongJudger.get_hu_fan(player, extra_card_id, **context)
        return fan >= 1 and fan > player.passed_hu_fan

    @staticmethod
    def is_rob_gong_card(players, current_player, game_id=""):
        next_player = (current_player + 1) % 2
        lis_pid = list()
        play_order = [next_player]

        for pid in play_order:
            players[pid].valid_act = dict()
        for pid in play_order:
            add_gong_card = players[current_player].add_gong_card
            if add_gong_card is None:
                players[pid].rob_gong_card = None
                continue
            is_hu = MahjongJudger.can_hu_with_extra_card(
                players[pid], add_gong_card.get_card_id(), game_id, rob_kong=True
            )
            if is_hu:
                lis_pid.append(pid)
                players[pid].valid_act[ActionType.ActionTypeHu] = add_gong_card.get_card_id()
                players[pid].valid_act[ActionType.ActionTypePass] = 1
                players[pid].rob_gong_card = add_gong_card
            else:
                players[pid].rob_gong_card = None
        if len(lis_pid) > 0:
            lis_pid.append(current_player)
        return lis_pid

    @staticmethod
    def is_target_card(players, current_player, card_to_use, game_id="", can_pg=True):
        next_player = (current_player + 1) % 2
        lis_pid = list()
        play_order = [next_player]

        for pid in play_order:
            players[pid].valid_act = dict()
        for pid in play_order:
            is_hu = MahjongJudger.can_hu_with_extra_card(
                players[pid],
                card_to_use.get_card_id(),
                game_id,
                deck_empty=not can_pg,
                after_kong=players[current_player].discard_after_gong,
            )
            if is_hu:
                lis_pid.append(pid)
                players[pid].valid_act[ActionType.ActionTypeHu] = card_to_use.get_card_id()

        if can_pg:
            for pid in play_order:
                pg_type, pg_card_id_list = MahjongJudger.judge_pg_with_extra_card(
                    players[pid], card_to_use, game_id
                )
                if pg_type is not None:
                    if pid not in lis_pid:
                        lis_pid.append(pid)
                    if pg_type == ActionType.ActionTypePong:
                        players[pid].valid_act[ActionType.ActionTypePong] = pg_card_id_list
                    elif pg_type == ActionType.ActionTypeGong:
                        players[pid].valid_act[ActionType.ActionTypePong] = pg_card_id_list
                        players[pid].valid_act[ActionType.ActionTypeGong] = pg_card_id_list
                    else:
                        raise ValueError(f"Illegal pg type {pg_type}")
                    break

        for pid in lis_pid:
            players[pid].valid_act[ActionType.ActionTypePass] = 1
        return lis_pid

    @staticmethod
    def judge_pg_with_extra_card(player, dealer_top_card, game_id=""):
        pg_type = None
        pg_card_ids = []
        card_id = dealer_top_card.get_card_id()
        if card_id == GUI_CARD_ID or card_id in player.que_range:
            return None, []
        cnt = len(player.dic_hand_id2card.get(card_id, []))
        if cnt == 3:
            pg_type = ActionType.ActionTypeGong
            pg_card_ids = [card_id]
        elif cnt == 2 and player.can_pong_card(card_id):
            pg_type = ActionType.ActionTypePong
            pg_card_ids = [card_id]
        return pg_type, pg_card_ids
