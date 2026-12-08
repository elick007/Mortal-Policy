# coding=utf-8
"""Fan calculation for two-player laizi mahjong."""
import math
from functools import lru_cache

from laizi.game.DEF import CARD3_SET_NUM, GUI_CARD_ID, NORMAL_CARD_IDS

CARD_ID_TO_INDEX = {card_id: index for index, card_id in enumerate(NORMAL_CARD_IDS)}


def _card_id(card):
    return card.get_card_id() if hasattr(card, "get_card_id") else card


def _card_ids(cards):
    return [_card_id(card) for card in cards]


def _get_suit(card_id):
    return card_id // 9


def _get_trait(card_id):
    return card_id % 9 + 1


def _count_hand_cards(state, player):
    hand_id2card = state.get("players_hand_id2card", {}).get(player)
    if hand_id2card is not None:
        return {
            card_id: len(runtime_ids)
            for card_id, runtime_ids in hand_id2card.items()
            if len(runtime_ids) > 0
        }
    counter = {}
    for card_id in _card_ids(state["players_hand"][player]):
        counter[card_id] = counter.get(card_id, 0) + 1
    return counter


def _all_player_melds(state, player):
    return state["players_pile"][player] + state["players_hidden_pile"][player]


def _normal_counter(counter):
    return {
        card_id: count
        for card_id, count in counter.items()
        if card_id != GUI_CARD_ID and count > 0
    }


def _all_non_gui_tiles(state, player):
    tiles = []
    for card_id, count in _normal_counter(_count_hand_cards(state, player)).items():
        tiles.extend([card_id] * count)
    for meld in _all_player_melds(state, player):
        tiles.extend(card_id for card_id in _card_ids(meld) if card_id != GUI_CARD_ID)
    return tiles


def _is_self_drawn(state, player):
    if "is_self_drawn" in state:
        return state.get("winner", player) == player and state["is_self_drawn"]
    hand = state["players_hand"][player]
    return bool(hand) and hand[-1].get_user_id() == player


def _is_all_jiang(state, player):
    tiles = _all_non_gui_tiles(state, player)
    if not tiles:
        return False
    for card_id in tiles:
        if _get_trait(card_id) not in [2, 5, 8]:
            return False
    return True


def _can_form_triplets_with_pair(counter):
    gui_num = counter.get(GUI_CARD_ID, 0)
    normal = _normal_counter(counter)
    total = sum(normal.values()) + gui_num
    if total % 3 != 2:
        return False

    pair_choices = list(normal.keys()) + [None]
    for pair_tile in pair_choices:
        remain = normal.copy()
        gui_left = gui_num
        if pair_tile is None:
            if gui_left < 2:
                continue
            gui_left -= 2
        else:
            used = min(remain[pair_tile], 2)
            remain[pair_tile] -= used
            if remain[pair_tile] == 0:
                del remain[pair_tile]
            gui_left -= 2 - used
            if gui_left < 0:
                continue

        need_gui = 0
        for count in remain.values():
            need_gui += (3 - count % 3) % 3
        if need_gui <= gui_left and (sum(remain.values()) + gui_left) % 3 == 0:
            return True
    return False


def _get_duiduihu_fan(state, player):
    for meld in _all_player_melds(state, player):
        meld_ids = _card_ids(meld)
        if not meld_ids or len(set(meld_ids)) != 1:
            return None, 0
    if not _can_form_triplets_with_pair(_count_hand_cards(state, player)):
        return None, 0
    if _is_all_jiang(state, player):
        return "JIANGDUI", 3
    return "DUIDUIHU", 1


def _get_qingyise_fan(state, player):
    suit = None
    for card_id in _all_non_gui_tiles(state, player):
        card_suit = _get_suit(card_id)
        if suit is None:
            suit = card_suit
        elif suit != card_suit:
            return None, 0
    return "QINGYISE", 2


def _can_form_pairs(normal, gui_num, pair_count):
    if sum(normal.values()) + gui_num != pair_count * 2:
        return False
    odds = sum(count % 2 for count in normal.values())
    return gui_num >= odds and (gui_num - odds) % 2 == 0


def _has_long_seven_pairs(normal, gui_num):
    return any(count >= 3 for count in normal.values())


def _get_seven_pairs_fan(state, player):
    if state["players_pile"][player] or state["players_hidden_pile"][player]:
        return None, 0

    counter = _count_hand_cards(state, player)
    gui_num = counter.get(GUI_CARD_ID, 0)
    normal = _normal_counter(counter)
    if not _can_form_pairs(normal, gui_num, 7):
        return None, 0

    has_long = _has_long_seven_pairs(normal, gui_num)
    if _is_all_jiang(state, player) and has_long:
        return "JIANGQIDUI", 4
    if has_long:
        return "LONGQIDUI", 2
    return "QIDUI", 2


def _remove_tiles(counts, card_ids):
    counts = list(counts)
    need_gui = 0
    for card_id in card_ids:
        index = CARD_ID_TO_INDEX[card_id]
        if counts[index] > 0:
            counts[index] -= 1
        else:
            need_gui += 1
    return tuple(counts), need_gui


def _can_form_terminal_hand(counter):
    gui_num = counter.get(GUI_CARD_ID, 0)
    normal = _normal_counter(counter)
    total = sum(normal.values()) + gui_num
    if total % 3 != 2:
        return False
    counts = tuple(normal.get(card_id, 0) for card_id in NORMAL_CARD_IDS)

    @lru_cache(None)
    def dfs(counts_tuple, gui_left, need_pair):
        normal_left = sum(counts_tuple)
        if normal_left == 0:
            if need_pair:
                return gui_left >= 2 and (gui_left - 2) % 3 == 0
            return gui_left % 3 == 0

        first_index = next(index for index, count in enumerate(counts_tuple) if count > 0)
        tile = NORMAL_CARD_IDS[first_index]
        suit = _get_suit(tile)
        trait = _get_trait(tile)

        if need_pair and trait in [1, 9]:
            next_counts, needed_gui = _remove_tiles(counts_tuple, [tile, tile])
            if needed_gui <= gui_left and dfs(next_counts, gui_left - needed_gui, False):
                return True

        if trait in [1, 9]:
            next_counts, needed_gui = _remove_tiles(counts_tuple, [tile, tile, tile])
            if needed_gui <= gui_left and dfs(next_counts, gui_left - needed_gui, need_pair):
                return True

        for start_trait in [1, 7]:
            sequence = [suit * 9 + start_trait - 1 + offset for offset in range(3)]
            if tile not in sequence:
                continue
            next_counts, needed_gui = _remove_tiles(counts_tuple, sequence)
            if needed_gui <= gui_left and dfs(next_counts, gui_left - needed_gui, need_pair):
                return True
        return False

    return dfs(counts, gui_num, True)


def _get_full19_fan(state, player):
    for meld in _all_player_melds(state, player):
        if not any(_get_trait(card_id) in [1, 9] for card_id in _card_ids(meld)):
            return None, 0
    if _can_form_terminal_hand(_count_hand_cards(state, player)):
        return "QUANYAOJIU", 3
    return None, 0


def _get_mengqing_fan(state, player):
    if state["players_pile"][player]:
        return None, 0
    gong_mode = state.get("players_gong_mode", {}).get(player, {})
    for _, mode in gong_mode.items():
        if mode != 0:
            return None, 0
    return "MENGQING", 1


def _get_zhongzhang_fan(state, player):
    tiles = _all_non_gui_tiles(state, player)
    if not tiles:
        return None, 0
    for card_id in tiles:
        if _get_trait(card_id) in [1, 9]:
            return None, 0
    return "ZHONGZHANG", 1


def _count_all_physical_tiles(state, player):
    counter = _normal_counter(_count_hand_cards(state, player))
    for meld in _all_player_melds(state, player):
        for card_id in _card_ids(meld):
            if card_id != GUI_CARD_ID:
                counter[card_id] = counter.get(card_id, 0) + 1
    return counter


def _get_root_fan(state, player):
    physical_counter = _count_all_physical_tiles(state, player)
    return sum(1 for tile in NORMAL_CARD_IDS if physical_counter.get(tile, 0) >= 4)


def _is_jin_gou_hu(state, player):
    num_melds = len(state["players_pile"][player]) + len(state["players_hidden_pile"][player])
    return num_melds == CARD3_SET_NUM and len(state["players_hand"][player]) == 2


def _get_kong_score(state, player):
    score = 0
    gong_mode = state.get("players_gong_mode", {}).get(player, {})
    non_scoring = state.get("players_non_scoring_gongs", {}).get(player, ())
    for meld in _all_player_melds(state, player):
        if len(meld) != 4:
            continue
        tile = _card_id(meld[0])
        if tile in non_scoring:
            continue
        mode = gong_mode.get(tile, 1)
        score += 1 if mode == 2 else 2
    return score


def get_kong_score(state, player):
    return _get_kong_score(state, player)


def calculate_fan(state, player, game_id="", include_context_fan=True):
    fan_names = []
    fan_scores = []

    duidui_item = _get_duiduihu_fan(state, player)
    seven_item = _get_seven_pairs_fan(state, player)
    terminal_item = _get_full19_fan(state, player)
    triplet_items = [duidui_item]
    if duidui_item[1] and terminal_item[1] and all(
        _get_trait(tile) in (1, 9) for tile in _all_non_gui_tiles(state, player)
    ):
        triplet_items.append(terminal_item)
    shape_items = max(
        ([seven_item], triplet_items, [terminal_item]),
        key=lambda items: sum(value for _, value in items),
    )

    fan_items = shape_items + [
        _get_qingyise_fan(state, player),
        _get_mengqing_fan(state, player),
        _get_zhongzhang_fan(state, player),
    ]

    fan = 0
    for name, value in fan_items:
        if value:
            fan += value
            fan_names.append(name)
            fan_scores.append(value)

    root_fan = _get_root_fan(state, player)
    if root_fan:
        fan += root_fan
        fan_names.append("GEN")
        fan_scores.append(root_fan)

    if _is_jin_gou_hu(state, player):
        fan += 1
        fan_names.append("JINGOUHU")
        fan_scores.append(1)

    if _count_hand_cards(state, player).get(GUI_CARD_ID, 0) == 0:
        fan += 1
        fan_names.append("WULAIZI")
        fan_scores.append(1)

    self_drawn = _is_self_drawn(state, player)
    opponent = 1 - player

    if include_context_fan:
        if self_drawn:
            fan += 1
            fan_names.append("ZIMO")
            fan_scores.append(1)

        if state.get("out_with_replacement_tile", False):
            fan += 1
            fan_names.append("GANGSHANGHUA")
            fan_scores.append(1)

        if state.get("is_rob_the_gong", False):
            fan += 1
            fan_names.append("QIANGGANGHU")
            fan_scores.append(1)
        elif not self_drawn and state.get("players_discard_after_gong", {}).get(opponent, False):
            fan += 1
            fan_names.append("GANGSHANGPAO")
            fan_scores.append(1)

        if self_drawn and len(state["deck"]) == 0:
            fan += 1
            fan_names.append("SAODIHU")
            fan_scores.append(1)

        if not self_drawn and len(state["deck"]) == 0:
            fan += 1
            fan_names.append("HAIDIPAO")
            fan_scores.append(1)

        if state.get("is_first_action", False):
            dealer_id = state.get("dealer", 0)
            sky_fan = 3 if player == dealer_id else 2
            fan += sky_fan
            fan_names.append("TIANHU" if player == dealer_id else "DIHU")
            fan_scores.append(sky_fan)

    fan = min(fan, 4)
    base_score = int(math.ldexp(1, fan))
    player_kong_score = _get_kong_score(state, player)
    opponent_score = _get_kong_score(state, opponent)
    player_score = base_score + player_kong_score
    score = player_score - opponent_score

    score_info = {
        "fan": fan,
        "base_score": base_score,
        "player_score": player_score,
        "opponent_score": opponent_score,
    }
    return score, fan_names, fan_scores, score_info
