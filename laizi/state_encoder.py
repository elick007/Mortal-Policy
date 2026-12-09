# coding=utf-8
"""Unified ego-centric (166, 28) state & (145,) legal mask encoder for mahjong_laizi.

Shared identically by:
1. Online game instances (`MahjongGame` via `encode_from_game`)
2. Offline/online replay parsing (`ReplayStateTracker`)
"""
import math
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from laizi.consts import (
    ACTION_SPACE,
    DISCARD_HISTORY_LENGTH,
    GLOBAL_ACTION_HISTORY_LENGTH,
    INITIAL_WALL_TILES,
    NUM_TILES,
    OBS_CHANNELS,
)
from laizi.game.DEF import (
    GUI_CARD_ID,
    QUE_OPTIONS,
    SUIT_PERMUTATIONS,
    ActionLabelRange,
    ActionType,
    encode_action,
    encode_kan_select_tile,
    get_suit_card_ids,
    permute_action_id,
    permute_tile_id,
)
from laizi.game.calculate_fan import calculate_fan
from laizi.game.judger import MahjongJudger, judge_hu_from_counts
from laizi.game.round import MahjongRound
from laizi.game.utils import AutoCleanCounter, encode_raw_laizi_card

# Precompute static geometry channels [0..3]
_STATIC_GEOMETRY = np.zeros((4, NUM_TILES), dtype=np.float32)
_STATIC_GEOMETRY[0, 0:9] = 1.0
_STATIC_GEOMETRY[1, 9:18] = 1.0
_STATIC_GEOMETRY[2, 18:27] = 1.0
_STATIC_GEOMETRY[3, GUI_CARD_ID] = 1.0

_GLOBAL_ACT_TYPES = (
    ActionType.ActionTypeDiscard,
    ActionType.ActionTypePong,
    ActionType.ActionTypeGong,
    ActionType.ActionTypeConcealedGong,
    ActionType.ActionTypeAddGong,
    ActionType.ActionTypePass,
)
_GLOBAL_ACT_TYPE_TO_OFFSET = {k: i for i, k in enumerate(_GLOBAL_ACT_TYPES)}

# Precompute column & action permutation tables for all 6 suit permutations
_PERM_TABLES = {}
for _perm in SUIT_PERMUTATIONS:
    _src_to_dst_col = np.array([permute_tile_id(c, _perm) for c in range(NUM_TILES)], dtype=np.int64)
    _dst_to_src_col = np.argsort(_src_to_dst_col)
    _src_to_dst_act = np.array([permute_action_id(a, _perm) for a in range(ACTION_SPACE)], dtype=np.int64)
    _dst_to_src_act = np.argsort(_src_to_dst_act)
    _PERM_TABLES[_perm] = (_dst_to_src_col, _src_to_dst_act, _dst_to_src_act)


def permute_sample(
    obs: np.ndarray,
    action_id: int,
    mask: np.ndarray,
    suit_perm: Tuple[int, int, int],
) -> Tuple[np.ndarray, int, np.ndarray]:
    """Apply an exact S_3 suit permutation to (obs, action_id, mask)."""
    if suit_perm == (0, 1, 2):
        return obs, int(action_id), mask
    dst_to_src_col, src_to_dst_act, dst_to_src_act = _PERM_TABLES[suit_perm]
    new_obs = np.empty_like(obs)
    new_obs[:4] = _STATIC_GEOMETRY
    new_obs[4:] = obs[4:, dst_to_src_col]
    new_action = int(src_to_dst_act[int(action_id)])
    new_mask = mask[dst_to_src_act]
    return new_obs, new_action, new_mask


def _fill_thermometer(plane_4x28: np.ndarray, counter: Dict[int, int]) -> None:
    for tid, cnt in counter.items():
        if cnt > 0 and 0 <= tid < NUM_TILES:
            plane_4x28[: min(cnt, 4), tid] = 1.0


def _write_discards_and_decay(
    obs: np.ndarray,
    base_ch: int,
    discards: Sequence[int],
    max_disc_len: int,
) -> None:
    window = discards[-DISCARD_HISTORY_LENGTH:]
    for i, tid in enumerate(window):
        if 0 <= tid < NUM_TILES:
            obs[base_ch + i, tid] = 1.0
    decay_ch = base_ch + DISCARD_HISTORY_LENGTH
    if discards and max_disc_len > 0:
        for turn, tid in enumerate(discards):
            if 0 <= tid < NUM_TILES:
                v = math.exp(-0.2 * float(max_disc_len - 1 - turn))
                if v > obs[decay_ch, tid]:
                    obs[decay_ch, tid] = v


def _write_meld_channels(
    obs: np.ndarray,
    base_ch: int,
    meld_tile_counts: Dict[int, int],
    pong_tiles: Sequence[int],
    direct_or_add_kong_tiles: Sequence[int],
    concealed_kong_tiles: Sequence[int],
    scoring_kong_tiles: Sequence[int],
) -> None:
    _fill_thermometer(obs[base_ch : base_ch + 4], meld_tile_counts)
    for t in pong_tiles:
        obs[base_ch + 4, t] = 1.0
    for t in direct_or_add_kong_tiles:
        obs[base_ch + 5, t] = 1.0
    for t in concealed_kong_tiles:
        obs[base_ch + 6, t] = 1.0
    for t in scoring_kong_tiles:
        obs[base_ch + 7, t] = 1.0


def _write_global_actions(
    obs: np.ndarray,
    base_ch: int,
    action_recorder: Sequence[Tuple[int, int, Optional[int]]],
    viewer_id: int,
) -> None:
    offset = 0
    for actor, act_type, card_id in reversed(action_recorder):
        if act_type not in _GLOBAL_ACT_TYPE_TO_OFFSET:
            continue
        # Never expose opponent's private PASS opportunities (discard or rob-kong),
        # while retaining the viewer's own PASS history.
        if act_type == ActionType.ActionTypePass and actor != viewer_id:
            continue
        ch = base_ch + offset * 8
        if card_id is not None and 0 <= card_id < NUM_TILES:
            obs[ch, card_id] = 1.0
        obs[ch + 1 + _GLOBAL_ACT_TYPE_TO_OFFSET[act_type], :] = 1.0
        if actor != viewer_id:
            obs[ch + 7, :] = 1.0
        offset += 1
        if offset >= GLOBAL_ACTION_HISTORY_LENGTH:
            break


def build_obs_tensor(
    *,
    viewer_id: int,
    dealer_id: int,
    in_define_que: bool,
    both_defined_que: bool,
    my_que: int,
    opp_que: int,
    left_num: int,
    my_hand_counter: Dict[int, int],
    my_meld_info: Tuple,
    opp_meld_info: Tuple,
    my_kong_score: int,
    opp_kong_score: int,
    visible_counter: Dict[int, int],
    my_discards: Sequence[int],
    opp_discards: Sequence[int],
    action_recorder: Sequence[Tuple[int, int, Optional[int]]],
    passed_hu_fan: int,
    my_is_menqing: bool,
    opp_is_menqing: bool,
    my_is_first_action: bool,
    my_is_gonging: bool,
    opp_discard_after_gong: bool,
    is_response_turn: bool,
    focus_tile: Optional[int],
    prospective_hu_fan: Optional[int],
    ankan_candidates: Sequence[int] = (),
    addkan_candidates: Sequence[int] = (),
    at_kan_select: bool = False,
) -> np.ndarray:
    """Assemble the (169, 28) float32 observation tensor."""
    obs = np.zeros((OBS_CHANNELS, NUM_TILES), dtype=np.float32)

    # [0..3] Static tile & suit geometry
    obs[0:4] = _STATIC_GEOMETRY

    # [4..7] Own hand tile counts
    _fill_thermometer(obs[4:8], my_hand_counter)

    # [8..10] Phase & que suits
    if in_define_que:
        obs[8, :] = 1.0
    if my_que in (0, 1, 2):
        obs[9, my_que * 9 : my_que * 9 + 9] = 1.0
    if both_defined_que and opp_que in (0, 1, 2):
        obs[10, opp_que * 9 : opp_que * 9 + 9] = 1.0

    # [11..16] Dealer & wall progress
    if viewer_id == dealer_id:
        obs[11, :] = 1.0
    clamped_left = min(max(int(left_num), 0), INITIAL_WALL_TILES)
    obs[12, :] = float(clamped_left) / float(INITIAL_WALL_TILES)
    if clamped_left == 0:
        obs[13, :] = 1.0
    if clamped_left <= 20:
        obs[14, :] = 1.0
    elif clamped_left <= 45:
        obs[15, :] = 1.0
    else:
        obs[16, :] = 1.0

    # [17..24] Own melds & [25..32] Opponent melds
    _write_meld_channels(obs, 17, *my_meld_info)
    _write_meld_channels(obs, 25, *opp_meld_info)

    # [33..36] Visible tiles summary
    _fill_thermometer(obs[33:37], visible_counter)

    # [37..83] Own discards + decay, [84..130] Opponent discards + decay
    max_disc_len = max(len(my_discards), len(opp_discards))
    _write_discards_and_decay(obs, 37, my_discards, max_disc_len)
    _write_discards_and_decay(obs, 84, opp_discards, max_disc_len)

    # [131..146] Recent global non-que actions
    _write_global_actions(obs, 131, action_recorder, viewer_id)

    # [147..152] Passed-hu fan threshold (-1 -> 0, 0..4 -> 1..5)
    ph_idx = min(max(int(passed_hu_fan) + 1, 0), 5)
    obs[147 + ph_idx, :] = 1.0

    # [153..158] Context flags
    if my_is_menqing:
        obs[153, :] = 1.0
    if opp_is_menqing:
        obs[154, :] = 1.0
    if my_is_first_action:
        obs[155, :] = 1.0
    if my_is_gonging:
        obs[156, :] = 1.0
    if opp_discard_after_gong:
        obs[157, :] = 1.0
    if is_response_turn:
        obs[158, :] = 1.0

    # [159] Focus tile
    if not in_define_que and focus_tile is not None and 0 <= focus_tile < NUM_TILES:
        obs[159, focus_tile] = 1.0

    # [160..164] Prospective hu fan one-hot when ACTION_HU is legal
    if prospective_hu_fan is not None and 0 <= prospective_hu_fan <= 4:
        obs[160 + int(prospective_hu_fan), :] = 1.0

    # [165] Net scoring kong differential
    kong_diff = max(-8.0, min(8.0, float(my_kong_score - opp_kong_score))) / 8.0
    obs[165, :] = kong_diff

    # [166..168] Candidate kong tiles and 2nd-step kan-select mode indicator
    for t in ankan_candidates:
        if 0 <= t < NUM_TILES:
            obs[166, t] = 1.0
    for t in addkan_candidates:
        if 0 <= t < NUM_TILES:
            obs[167, t] = 1.0
    if at_kan_select:
        obs[168, :] = 1.0

    return obs


def _extract_player_meld_info(player) -> Tuple[Tuple, int]:
    meld_counts: Dict[int, int] = {}
    pong_tiles = []
    direct_or_add_kong_tiles = []
    concealed_kong_tiles = []
    scoring_kong_tiles = []
    kong_score = 0

    for meld in player.pile:
        if not meld:
            continue
        tid = meld[0].get_card_id()
        n = len(meld)
        meld_counts[tid] = meld_counts.get(tid, 0) + n
        if n == 3:
            pong_tiles.append(tid)
        elif n == 4:
            direct_or_add_kong_tiles.append(tid)
            if tid not in player.non_scoring_gongs:
                scoring_kong_tiles.append(tid)
                mode = player.gong_mode.get(tid, 1)
                kong_score += 1 if mode == 2 else 2

    for meld in player.hidden_pile:
        if not meld:
            continue
        tid = meld[0].get_card_id()
        n = len(meld)
        meld_counts[tid] = meld_counts.get(tid, 0) + n
        if n == 4:
            concealed_kong_tiles.append(tid)
            if tid not in player.non_scoring_gongs:
                scoring_kong_tiles.append(tid)
                kong_score += 2

    return (
        meld_counts,
        pong_tiles,
        direct_or_add_kong_tiles,
        concealed_kong_tiles,
        scoring_kong_tiles,
    ), kong_score


def encode_from_game(game, player_id: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Encode (obs, legal_mask) directly from an active `laizi.game.MahjongGame`."""
    if player_id is None:
        player_id = game.get_player_id()
    opp_id = 1 - player_id
    state = game.get_state(player_id)
    legal_dict = game.get_legal_actions(state, game.game_id)

    ankan_cands = tuple(legal_dict.get(ActionType.ActionTypeConcealedGong, ()))
    addkan_cands = tuple(legal_dict.get(ActionType.ActionTypeAddGong, ()))
    pending_kan = game.round.pending_kan_select
    at_kan_select = pending_kan is not None

    mask = np.zeros(ACTION_SPACE, dtype=bool)
    if at_kan_select:
        select_cands = (
            ankan_cands if pending_kan == ActionType.ActionTypeConcealedGong else addkan_cands
        )
        for t in select_cands:
            mask[encode_kan_select_tile(t)] = True
    else:
        for act_type, act_vals in legal_dict.items():
            if act_type in (
                ActionType.ActionTypeHu,
                ActionType.ActionTypePass,
                ActionType.ActionTypePong,
                ActionType.ActionTypeGong,
                ActionType.ActionTypeConcealedGong,
                ActionType.ActionTypeAddGong,
            ):
                mask[encode_action(act_type, None)] = True
            else:
                for v in act_vals:
                    mask[encode_action(act_type, v)] = True

    me = game.players[player_id]
    opp = game.players[opp_id]
    in_define_que = game.round.phase == MahjongRound.PHASE_DEFINE_QUE
    both_defined_que = me.que != -1 and opp.que != -1
    left_num = len(game.dealer.deck)

    my_meld_info, my_kong_score = _extract_player_meld_info(me)
    opp_meld_info, opp_kong_score = _extract_player_meld_info(opp)

    visible_counter: Dict[int, int] = dict(game.dealer.table_tile_counter)
    for tid, cnt in my_meld_info[0].items():
        visible_counter[tid] = visible_counter.get(tid, 0) + cnt
    for tid, cnt in opp_meld_info[0].items():
        visible_counter[tid] = visible_counter.get(tid, 0) + cnt
    for tid, cnt in me.hand_tile_counter.items():
        visible_counter[tid] = visible_counter.get(tid, 0) + cnt

    is_response_turn = (not in_define_que) and (len(me.hand) % 3 == 1)
    focus_tile = None
    if not in_define_que:
        if is_response_turn:
            if me.rob_gong_card is not None:
                focus_tile = me.rob_gong_card.get_card_id()
            elif game.dealer.get_table_top() is not None:
                focus_tile = game.dealer.get_table_top().get_card_id()
        elif not me.discard_only:
            focus_tile = me.last_drawn_card_id

    prospective_hu_fan = None
    if mask[ActionLabelRange.ACTION_HU]:
        extra_cid = None if len(me.hand) % 3 == 2 else focus_tile
        prospective_hu_fan = MahjongJudger.get_hu_fan(
            me,
            extra_cid,
            deck_empty=(left_num == 0),
            after_kong=opp.discard_after_gong,
            rob_kong=(me.rob_gong_card is not None),
            include_self_drawn_fan=True,
        )

    obs = build_obs_tensor(
        viewer_id=player_id,
        dealer_id=game.dealer_id,
        in_define_que=in_define_que,
        both_defined_que=both_defined_que,
        my_que=me.que,
        opp_que=opp.que,
        left_num=left_num,
        my_hand_counter=me.hand_tile_counter,
        my_meld_info=my_meld_info,
        opp_meld_info=opp_meld_info,
        my_kong_score=my_kong_score,
        opp_kong_score=opp_kong_score,
        visible_counter=visible_counter,
        my_discards=me.history_card_ids,
        opp_discards=opp.history_card_ids,
        action_recorder=game.round.action_recorder,
        passed_hu_fan=me.passed_hu_fan,
        my_is_menqing=me.is_menqing(),
        opp_is_menqing=opp.is_menqing(),
        my_is_first_action=me.is_first_action,
        my_is_gonging=me.is_gonging,
        opp_discard_after_gong=opp.discard_after_gong,
        is_response_turn=is_response_turn,
        focus_tile=focus_tile,
        prospective_hu_fan=prospective_hu_fan,
        ankan_candidates=ankan_cands,
        addkan_candidates=addkan_cands,
        at_kan_select=at_kan_select,
    )
    return obs, mask


class _ReplaySeatState:
    """Lightweight per-seat state for fast offline replay playback without card objects."""

    __slots__ = (
        "seat",
        "dealer_id",
        "hand_counter",
        "discards",
        "furo",
        "gong_mode",
        "non_scoring_gongs",
        "que",
        "que_range",
        "discard_only",
        "is_first_action",
        "is_gonging",
        "discard_after_gong",
        "passed_hu_fan",
        "last_drawn_tile",
    )

    def __init__(self, seat: int, dealer_id: int, initial_tiles: Sequence[int]):
        self.seat = seat
        self.dealer_id = dealer_id
        self.hand_counter = AutoCleanCounter(initial_tiles)
        self.discards: List[int] = []
        # key: (furo_kind, tile_id) where furo_kind: 1=pong, 2=concealed_kong, 3=direct_or_add_kong
        self.furo: OrderedDict = OrderedDict()
        self.gong_mode: Dict[int, int] = {}  # 0=concealed, 1=direct, 2=add
        self.non_scoring_gongs = set()
        self.que = -1
        self.que_range = set()
        self.discard_only = False
        self.is_first_action = True
        self.is_gonging = False
        self.discard_after_gong = False
        self.passed_hu_fan = -1
        # Opening 14-tile dealer hands in offline replays are sorted (and may undergo
        # exchange-three), so the 14th dealt tile cannot be recovered. Keep turn-1
        # focus_tile unset consistently in both offline and online encoding; subsequent
        # draws populate last_drawn_tile normally.
        self.last_drawn_tile = None

    def apply_exchange_three(self, raw_cards) -> None:
        half = len(raw_cards) // 2
        for idx, raw in enumerate(raw_cards):
            tid = encode_raw_laizi_card(raw)
            if idx < half:
                self.hand_counter[tid] -= 1
            else:
                self.hand_counter[tid] += 1

    def define_que(self, suit: int) -> None:
        self.que = suit
        self.que_range = set(get_suit_card_ids(suit))

    def has_que_card(self) -> bool:
        return any(t in self.que_range for t in self.hand_counter)

    def is_menqing(self) -> bool:
        for fk, _ in self.furo.keys():
            if fk != 2:
                return False
        return True

    def playable_cards(self) -> List[int]:
        if self.que == -1:
            return []
        que_cards = sorted(t for t in self.hand_counter if t in self.que_range)
        if que_cards:
            return que_cards
        return sorted(t for t in self.hand_counter if t != GUI_CARD_ID)

    def extract_meld_info(self) -> Tuple[Tuple, int]:
        meld_counts: Dict[int, int] = {}
        pong_tiles = []
        direct_or_add_kong_tiles = []
        concealed_kong_tiles = []
        scoring_kong_tiles = []
        kong_score = 0
        for (fk, tid), n in self.furo.items():
            meld_counts[tid] = meld_counts.get(tid, 0) + n
            if fk == 1:
                pong_tiles.append(tid)
            elif fk == 3:
                direct_or_add_kong_tiles.append(tid)
                if tid not in self.non_scoring_gongs:
                    scoring_kong_tiles.append(tid)
                    kong_score += 1 if self.gong_mode.get(tid, 1) == 2 else 2
            elif fk == 2:
                concealed_kong_tiles.append(tid)
                if tid not in self.non_scoring_gongs:
                    scoring_kong_tiles.append(tid)
                    kong_score += 2
        return (
            meld_counts,
            pong_tiles,
            direct_or_add_kong_tiles,
            concealed_kong_tiles,
            scoring_kong_tiles,
        ), kong_score


class ReplayStateTracker:
    """Exact state machine & encoder for replaying `laizi_data` rounds without RLCard overhead."""

    def __init__(self, dealer_id: int, hand0: Sequence[int], hand1: Sequence[int]):
        self.dealer_id = int(dealer_id)
        self.left_num = INITIAL_WALL_TILES
        self.seats = [
            _ReplaySeatState(0, self.dealer_id, hand0),
            _ReplaySeatState(1, self.dealer_id, hand1),
        ]
        self.table_tile_counter = AutoCleanCounter()
        self.action_recorder: List[Tuple[int, int, Optional[int]]] = []

    def _judge_hu_shape(self, seat: int, extra_tile: Optional[int] = None) -> bool:
        p = self.seats[seat]
        if extra_tile is not None and extra_tile in p.que_range:
            return False
        if p.que != -1 and p.has_que_card():
            return False
        counts = [0] * NUM_TILES
        for t, c in p.hand_counter.items():
            counts[t] = c
        if extra_tile is not None:
            counts[extra_tile] += 1
        suit_mask = (
            int(any(counts[:9]))
            | (int(any(counts[9:18])) << 1)
            | (int(any(counts[18:27])) << 2)
        )
        for _, tid in p.furo.keys():
            if tid != GUI_CARD_ID:
                suit_mask |= 1 << (tid // 9)
        return judge_hu_from_counts(tuple(counts), suit_mask)

    def get_hu_fan(
        self,
        seat: int,
        extra_tile: Optional[int] = None,
        *,
        rob_kong: bool = False,
        include_self_drawn_fan: bool = True,
    ) -> int:
        p = self.seats[seat]
        opp = self.seats[1 - seat]
        self_drawn = extra_tile is None
        hand_list = []
        for t, c in p.hand_counter.items():
            hand_list.extend([t] * c)
        if extra_tile is not None:
            hand_list.append(extra_tile)
        pile = [[tid] * n for (fk, tid), n in p.furo.items() if fk in (1, 3)]
        hidden_pile = [[tid] * n for (fk, tid), n in p.furo.items() if fk == 2]
        state = {
            "players_hand": {seat: hand_list, 1 - seat: []},
            "players_pile": {seat: pile, 1 - seat: []},
            "players_hidden_pile": {seat: hidden_pile, 1 - seat: []},
            "players_gong_mode": {seat: p.gong_mode, 1 - seat: {}},
            "players_discard_after_gong": {1 - seat: opp.discard_after_gong},
            "deck": [] if self.left_num == 0 else [None],
            "winner": seat,
            "dealer": self.dealer_id,
            "is_self_drawn": self_drawn,
            "is_first_action": p.is_first_action,
            "out_with_replacement_tile": self_drawn and p.is_gonging,
            "is_rob_the_gong": rob_kong,
        }
        _, fan_names, fan_scores, score_info = calculate_fan(state, seat)
        if self_drawn and not include_self_drawn_fan:
            return min(4, sum(v for n, v in zip(fan_names, fan_scores) if n != "ZIMO"))
        return score_info["fan"]

    def can_hu(self, seat: int, extra_tile: Optional[int] = None, *, rob_kong: bool = False) -> Tuple[bool, int]:
        if not self._judge_hu_shape(seat, extra_tile=extra_tile):
            return False, 0
        fan = self.get_hu_fan(seat, extra_tile=extra_tile, rob_kong=rob_kong, include_self_drawn_fan=True)
        if extra_tile is None:
            return True, fan
        return (fan >= 1 and fan > self.seats[seat].passed_hu_fan), fan

    def can_pong(self, seat: int, tile_id: int) -> bool:
        if self.left_num <= 0 or tile_id == GUI_CARD_ID:
            return False
        p = self.seats[seat]
        if p.que == -1 or tile_id in p.que_range or p.hand_counter.get(tile_id, 0) < 2:
            return False
        return any(
            t != GUI_CARD_ID and c > (2 if t == tile_id else 0)
            for t, c in p.hand_counter.items()
        )

    def can_direct_kong(self, seat: int, tile_id: int) -> bool:
        if self.left_num <= 0 or tile_id == GUI_CARD_ID:
            return False
        p = self.seats[seat]
        if p.que == -1 or tile_id in p.que_range:
            return False
        return p.hand_counter.get(tile_id, 0) == 3

    def concealed_kong_tiles(self, seat: int) -> List[int]:
        p = self.seats[seat]
        if self.left_num <= 0 or p.que == -1 or p.discard_only:
            return []
        return [
            t
            for t, c in sorted(p.hand_counter.items())
            if c == 4 and t != GUI_CARD_ID and t not in p.que_range
        ]

    def add_kong_tiles(self, seat: int) -> List[int]:
        p = self.seats[seat]
        if self.left_num <= 0 or p.que == -1 or p.discard_only:
            return []
        res = []
        for fk, tid in p.furo.keys():
            if fk == 1 and tid != GUI_CARD_ID and tid not in p.que_range and p.hand_counter.get(tid, 0) >= 1:
                res.append(tid)
        return res

    def encode_define_que(self, seat: int) -> Tuple[np.ndarray, np.ndarray]:
        mask = np.zeros(ACTION_SPACE, dtype=bool)
        for q in QUE_OPTIONS:
            mask[encode_action(ActionType.ActionTypeDefineQue, q)] = True
        obs = self._build_obs(
            seat,
            in_define_que=True,
            both_defined_que=False,
            is_response_turn=False,
            focus_tile=None,
            prospective_hu_fan=None,
        )
        return obs, mask

    def encode_self_turn(self, seat: int) -> Tuple[np.ndarray, np.ndarray, bool, List[int], List[int]]:
        p = self.seats[seat]
        mask = np.zeros(ACTION_SPACE, dtype=bool)
        can_hu = False
        hu_fan = None
        ankan_tiles = self.concealed_kong_tiles(seat)
        addkan_tiles = self.add_kong_tiles(seat)
        if not p.discard_only:
            can_hu, fan_val = self.can_hu(seat, extra_tile=None)
            if can_hu:
                mask[ActionLabelRange.ACTION_HU] = True
                hu_fan = fan_val
            if ankan_tiles:
                mask[ActionLabelRange.ACTION_CONCEALED_GONG] = True
            if addkan_tiles:
                mask[ActionLabelRange.ACTION_ADD_GONG] = True
        for t in p.playable_cards():
            mask[encode_action(ActionType.ActionTypeDiscard, t)] = True

        obs = self._build_obs(
            seat,
            in_define_que=False,
            both_defined_que=True,
            is_response_turn=False,
            focus_tile=None if p.discard_only else p.last_drawn_tile,
            prospective_hu_fan=hu_fan,
            ankan_candidates=ankan_tiles,
            addkan_candidates=addkan_tiles,
            at_kan_select=False,
        )
        return obs, mask, can_hu, ankan_tiles, addkan_tiles

    def encode_kan_select(
        self,
        seat: int,
        kan_type: int,
        ankan_tiles: Sequence[int],
        addkan_tiles: Sequence[int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        p = self.seats[seat]
        mask = np.zeros(ACTION_SPACE, dtype=bool)
        select_cands = ankan_tiles if kan_type == ActionType.ActionTypeConcealedGong else addkan_tiles
        for t in select_cands:
            mask[encode_kan_select_tile(t)] = True

        obs = self._build_obs(
            seat,
            in_define_que=False,
            both_defined_que=True,
            is_response_turn=False,
            focus_tile=None if p.discard_only else p.last_drawn_tile,
            prospective_hu_fan=None,
            ankan_candidates=ankan_tiles,
            addkan_candidates=addkan_tiles,
            at_kan_select=True,
        )
        return obs, mask

    def encode_discard_response(self, seat: int, tile_id: int) -> Optional[Tuple[np.ndarray, np.ndarray, bool, bool]]:
        can_hu, fan_val = self.can_hu(seat, extra_tile=tile_id, rob_kong=False)
        can_pon = self.can_pong(seat, tile_id)
        can_dkan = self.can_direct_kong(seat, tile_id)
        if not (can_hu or can_pon or can_dkan):
            return None
        mask = np.zeros(ACTION_SPACE, dtype=bool)
        mask[ActionLabelRange.ACTION_PASS] = True
        if can_hu:
            mask[ActionLabelRange.ACTION_HU] = True
        if can_pon:
            mask[ActionLabelRange.ACTION_PONG] = True
        if can_dkan:
            mask[ActionLabelRange.ACTION_GONG] = True

        obs = self._build_obs(
            seat,
            in_define_que=False,
            both_defined_que=True,
            is_response_turn=True,
            focus_tile=tile_id,
            prospective_hu_fan=fan_val if can_hu else None,
        )
        return obs, mask, can_hu, can_dkan

    def encode_rob_kong_response(self, seat: int, tile_id: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        can_hu, fan_val = self.can_hu(seat, extra_tile=tile_id, rob_kong=True)
        if not can_hu:
            return None
        mask = np.zeros(ACTION_SPACE, dtype=bool)
        mask[ActionLabelRange.ACTION_HU] = True
        mask[ActionLabelRange.ACTION_PASS] = True
        obs = self._build_obs(
            seat,
            in_define_que=False,
            both_defined_que=True,
            is_response_turn=True,
            focus_tile=tile_id,
            prospective_hu_fan=fan_val,
        )
        return obs, mask

    def _build_obs(
        self,
        seat: int,
        *,
        in_define_que: bool,
        both_defined_que: bool,
        is_response_turn: bool,
        focus_tile: Optional[int],
        prospective_hu_fan: Optional[int],
        ankan_candidates: Sequence[int] = (),
        addkan_candidates: Sequence[int] = (),
        at_kan_select: bool = False,
    ) -> np.ndarray:
        me = self.seats[seat]
        opp = self.seats[1 - seat]
        my_meld_info, my_kong_score = me.extract_meld_info()
        opp_meld_info, opp_kong_score = opp.extract_meld_info()

        visible_counter: Dict[int, int] = dict(self.table_tile_counter)
        for tid, cnt in my_meld_info[0].items():
            visible_counter[tid] = visible_counter.get(tid, 0) + cnt
        for tid, cnt in opp_meld_info[0].items():
            visible_counter[tid] = visible_counter.get(tid, 0) + cnt
        for tid, cnt in me.hand_counter.items():
            visible_counter[tid] = visible_counter.get(tid, 0) + cnt

        return build_obs_tensor(
            viewer_id=seat,
            dealer_id=self.dealer_id,
            in_define_que=in_define_que,
            both_defined_que=both_defined_que,
            my_que=me.que,
            opp_que=opp.que,
            left_num=self.left_num,
            my_hand_counter=me.hand_counter,
            my_meld_info=my_meld_info,
            opp_meld_info=opp_meld_info,
            my_kong_score=my_kong_score,
            opp_kong_score=opp_kong_score,
            visible_counter=visible_counter,
            my_discards=me.discards,
            opp_discards=opp.discards,
            action_recorder=self.action_recorder,
            passed_hu_fan=me.passed_hu_fan,
            my_is_menqing=me.is_menqing(),
            opp_is_menqing=opp.is_menqing(),
            my_is_first_action=me.is_first_action,
            my_is_gonging=me.is_gonging,
            opp_discard_after_gong=opp.discard_after_gong,
            is_response_turn=is_response_turn,
            focus_tile=focus_tile,
            prospective_hu_fan=prospective_hu_fan,
            ankan_candidates=ankan_candidates,
            addkan_candidates=addkan_candidates,
            at_kan_select=at_kan_select,
        )

    # ---- State transition helpers matching MahjongRound ----
    def record_passed_hu(self, seat: int, extra_tile: Optional[int] = None, *, rob_kong: bool = False) -> None:
        fan = self.get_hu_fan(seat, extra_tile=extra_tile, rob_kong=rob_kong, include_self_drawn_fan=False)
        self.seats[seat].passed_hu_fan = max(self.seats[seat].passed_hu_fan, fan)

    def record_passed_gongs(self, seat: int, tiles: Sequence[int]) -> None:
        self.seats[seat].non_scoring_gongs.update(tiles)

    def apply_draw(self, seat: int, tile_id: int) -> None:
        p = self.seats[seat]
        p.hand_counter[tile_id] += 1
        p.passed_hu_fan = -1
        p.last_drawn_tile = tile_id
        self.left_num -= 1

    def apply_discard(self, seat: int, tile_id: int) -> None:
        p = self.seats[seat]
        p.hand_counter[tile_id] -= 1
        p.discards.append(tile_id)
        self.table_tile_counter[tile_id] += 1
        p.is_first_action = False
        p.discard_after_gong = p.is_gonging
        p.is_gonging = False
        p.discard_only = False
        p.last_drawn_tile = None
        self.action_recorder.append((seat, ActionType.ActionTypeDiscard, tile_id))

    def apply_pass(self, seat: int, tile_id: int) -> None:
        self.action_recorder.append((seat, ActionType.ActionTypePass, tile_id))

    def apply_pong(self, seat: int, tile_id: int) -> None:
        for s in self.seats:
            s.is_first_action = False
        p = self.seats[seat]
        self.table_tile_counter[tile_id] -= 1
        p.hand_counter[tile_id] -= 2
        p.furo[(1, tile_id)] = 3
        p.discard_only = True
        p.discard_after_gong = False
        p.passed_hu_fan = -1
        p.last_drawn_tile = None
        self.action_recorder.append((seat, ActionType.ActionTypePong, tile_id))

    def apply_direct_kong(self, seat: int, tile_id: int) -> None:
        for s in self.seats:
            s.is_first_action = False
        p = self.seats[seat]
        self.table_tile_counter[tile_id] -= 1
        p.hand_counter[tile_id] = 0
        p.furo[(3, tile_id)] = 4
        p.gong_mode[tile_id] = 1
        p.is_gonging = True
        p.discard_after_gong = False
        p.last_drawn_tile = None
        self.action_recorder.append((seat, ActionType.ActionTypeGong, tile_id))

    def apply_concealed_kong(self, seat: int, tile_id: int) -> None:
        p = self.seats[seat]
        p.hand_counter[tile_id] = 0
        p.furo[(2, tile_id)] = 4
        p.gong_mode[tile_id] = 0
        p.is_first_action = False
        p.is_gonging = True
        p.discard_after_gong = False
        p.last_drawn_tile = None
        self.action_recorder.append((seat, ActionType.ActionTypeConcealedGong, tile_id))

    def apply_add_kong(self, seat: int, tile_id: int) -> None:
        for s in self.seats:
            s.is_first_action = False
        p = self.seats[seat]
        p.hand_counter[tile_id] -= 1
        items = [
            ((3, tile_id), 4) if k == (1, tile_id) else (k, v)
            for k, v in p.furo.items()
        ]
        p.furo = OrderedDict(items)
        p.gong_mode[tile_id] = 2
        p.is_gonging = True
        p.discard_after_gong = False
        p.last_drawn_tile = None
        self.action_recorder.append((seat, ActionType.ActionTypeAddGong, tile_id))
