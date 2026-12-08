# coding=utf-8
"""Core constants, compact 36-dim Mortal-style action labels, and suit-symmetry helpers."""
from itertools import permutations


class ActionType:
    ActionTypeNull = 0
    ActionTypeDiscard = 2
    ActionTypePong = 4
    ActionTypeGong = 5
    ActionTypeHu = 6
    ActionTypePass = 7
    ActionTypeConcealedGong = 8
    ActionTypeAddGong = 11
    ActionTypeDefineQue = 12


class CardIdDef:
    CHARACTERS_1 = 0
    CHARACTERS_2 = 1
    CHARACTERS_3 = 2
    CHARACTERS_4 = 3
    CHARACTERS_5 = 4
    CHARACTERS_6 = 5
    CHARACTERS_7 = 6
    CHARACTERS_8 = 7
    CHARACTERS_9 = 8

    DOTS_1 = 9
    DOTS_2 = 10
    DOTS_3 = 11
    DOTS_4 = 12
    DOTS_5 = 13
    DOTS_6 = 14
    DOTS_7 = 15
    DOTS_8 = 16
    DOTS_9 = 17

    BAMBOO_1 = 18
    BAMBOO_2 = 19
    BAMBOO_3 = 20
    BAMBOO_4 = 21
    BAMBOO_5 = 22
    BAMBOO_6 = 23
    BAMBOO_7 = 24
    BAMBOO_8 = 25
    BAMBOO_9 = 26

    GUI = 27


class SuitDef:
    CHARACTERS = 0
    DOTS = 1
    BAMBOO = 2


CHARACTERS_CARD_IDS = list(range(CardIdDef.CHARACTERS_1, CardIdDef.CHARACTERS_9 + 1))
DOTS_CARD_IDS = list(range(CardIdDef.DOTS_1, CardIdDef.DOTS_9 + 1))
BAMBOO_CARD_IDS = list(range(CardIdDef.BAMBOO_1, CardIdDef.BAMBOO_9 + 1))
NORMAL_CARD_IDS = CHARACTERS_CARD_IDS + DOTS_CARD_IDS + BAMBOO_CARD_IDS
GUI_CARD_ID = CardIdDef.GUI
ALL_CARD_IDS = NORMAL_CARD_IDS + [GUI_CARD_ID]
_NORMAL_CARD_ID_SET = frozenset(NORMAL_CARD_IDS)
_ALL_CARD_ID_SET = frozenset(ALL_CARD_IDS)

QUE_OPTIONS = [SuitDef.CHARACTERS, SuitDef.DOTS, SuitDef.BAMBOO]
QUE_NAME_TO_ID = {
    "characters": SuitDef.CHARACTERS,
    "dots": SuitDef.DOTS,
    "bamboo": SuitDef.BAMBOO,
}

MAX_HAND_CARD_NUM = 14
CARD3_SET_NUM = 4

SUIT_PERMUTATIONS = tuple(permutations((0, 1, 2)))


def get_suit(card_id):
    if card_id == GUI_CARD_ID:
        return None
    if card_id not in _NORMAL_CARD_ID_SET:
        raise ValueError(f"Unknown mahjong_laizi card id: {card_id}")
    return card_id // 9


def get_suit_card_ids(suit):
    suit = normalize_que(suit)
    begin = suit * 9
    return list(range(begin, begin + 9))


def normalize_que(que):
    if isinstance(que, str):
        if que not in QUE_NAME_TO_ID:
            raise ValueError(f"Unknown que option: {que}")
        return QUE_NAME_TO_ID[que]
    if que not in QUE_OPTIONS:
        raise ValueError(f"Unknown que option: {que}")
    return que


class ActionLabelRange:
    """Compact 36-dim Mortal-style action space:

    - 0:     HU (zimo / ron / rob-kong)
    - 1:     PASS
    - 2..4:  DEFINE_QUE (characters=0, dots=1, bamboo=2)
    - 5:     PONG (unique opponent discard tile)
    - 6:     GONG (direct kong on unique opponent discard tile)
    - 7:     CONCEALED_GONG (direct if 1 candidate, else enters kan_select)
    - 8:     ADD_GONG (direct if 1 candidate, else enters kan_select)
    - 9..35: DISCARD normal tile 0..26 (reused as kan_select tile choice when at_kan_select=True)
    """

    ACTION_HU = 0
    ACTION_PASS = 1
    ACTION_DEFINE_QUE_BEG = 2
    ACTION_DEFINE_QUE_END = ACTION_DEFINE_QUE_BEG + len(QUE_OPTIONS) - 1  # 4
    ACTION_PONG = ACTION_DEFINE_QUE_END + 1                                # 5
    ACTION_GONG = ACTION_PONG + 1                                          # 6
    ACTION_CONCEALED_GONG = ACTION_GONG + 1                                # 7
    ACTION_ADD_GONG = ACTION_CONCEALED_GONG + 1                            # 8
    ACTION_DISCARD_BEG = ACTION_ADD_GONG + 1                               # 9
    ACTION_DISCARD_END = ACTION_DISCARD_BEG + len(NORMAL_CARD_IDS) - 1     # 35
    ACTION_VALID = ACTION_DISCARD_END + 1                                  # 36


def card_id_to_action_offset(card_id):
    if card_id not in _NORMAL_CARD_ID_SET:
        raise ValueError(f"Card id {card_id} is not a discardable/kongable normal tile (0..26)")
    return card_id


def action_offset_to_card_id(offset):
    if not 0 <= offset < len(NORMAL_CARD_IDS):
        raise ValueError(f"Unknown mahjong_laizi normal tile action offset: {offset}")
    return NORMAL_CARD_IDS[offset]


def que_to_action_offset(que):
    return normalize_que(que)


def action_offset_to_que(offset):
    if not 0 <= offset < len(QUE_OPTIONS):
        raise ValueError(f"Unknown mahjong_laizi que action offset: {offset}")
    return QUE_OPTIONS[offset]


ACTION_ID_TO_ACTION = [None] * ActionLabelRange.ACTION_VALID
ACTION_ID_TO_ACTION[ActionLabelRange.ACTION_HU] = (ActionType.ActionTypeHu, None)
ACTION_ID_TO_ACTION[ActionLabelRange.ACTION_PASS] = (ActionType.ActionTypePass, None)
for _offset in range(len(QUE_OPTIONS)):
    ACTION_ID_TO_ACTION[ActionLabelRange.ACTION_DEFINE_QUE_BEG + _offset] = (
        ActionType.ActionTypeDefineQue,
        action_offset_to_que(_offset),
    )
ACTION_ID_TO_ACTION[ActionLabelRange.ACTION_PONG] = (ActionType.ActionTypePong, None)
ACTION_ID_TO_ACTION[ActionLabelRange.ACTION_GONG] = (ActionType.ActionTypeGong, None)
ACTION_ID_TO_ACTION[ActionLabelRange.ACTION_CONCEALED_GONG] = (
    ActionType.ActionTypeConcealedGong,
    None,
)
ACTION_ID_TO_ACTION[ActionLabelRange.ACTION_ADD_GONG] = (ActionType.ActionTypeAddGong, None)
for _offset in range(len(NORMAL_CARD_IDS)):
    ACTION_ID_TO_ACTION[ActionLabelRange.ACTION_DISCARD_BEG + _offset] = (
        ActionType.ActionTypeDiscard,
        action_offset_to_card_id(_offset),
    )


def encode_action(action_type, action_val=None) -> int:
    if isinstance(action_type, tuple):
        action_type, action_val = action_type
    if action_type == ActionType.ActionTypeHu:
        return ActionLabelRange.ACTION_HU
    if action_type == ActionType.ActionTypePass:
        return ActionLabelRange.ACTION_PASS
    if action_type == ActionType.ActionTypeDefineQue:
        return ActionLabelRange.ACTION_DEFINE_QUE_BEG + que_to_action_offset(action_val)
    if action_type == ActionType.ActionTypePong:
        return ActionLabelRange.ACTION_PONG
    if action_type == ActionType.ActionTypeGong:
        return ActionLabelRange.ACTION_GONG
    if action_type == ActionType.ActionTypeConcealedGong:
        return ActionLabelRange.ACTION_CONCEALED_GONG
    if action_type == ActionType.ActionTypeAddGong:
        return ActionLabelRange.ACTION_ADD_GONG
    if action_type == ActionType.ActionTypeDiscard:
        return ActionLabelRange.ACTION_DISCARD_BEG + card_id_to_action_offset(action_val)
    raise ValueError(f"Unsupported mahjong_laizi action: {(action_type, action_val)}")


def encode_kan_select_tile(card_id: int) -> int:
    """Encode the 2nd-step kong tile choice reusing slots 9..35."""
    return ActionLabelRange.ACTION_DISCARD_BEG + card_id_to_action_offset(card_id)


def decode_action(action_id: int):
    idx = int(action_id)
    if 0 <= idx < ActionLabelRange.ACTION_VALID:
        return ACTION_ID_TO_ACTION[idx]
    raise ValueError(f"Action id out of range [0, {ActionLabelRange.ACTION_VALID}): {action_id}")


def permute_tile_id(tile_id: int, suit_perm) -> int:
    if tile_id is None or tile_id < 0 or tile_id == GUI_CARD_ID:
        return tile_id
    suit = tile_id // 9
    rank = tile_id % 9
    return suit_perm[suit] * 9 + rank


def permute_action_id(action_id: int, suit_perm) -> int:
    idx = int(action_id)
    if idx in (
        ActionLabelRange.ACTION_HU,
        ActionLabelRange.ACTION_PASS,
        ActionLabelRange.ACTION_PONG,
        ActionLabelRange.ACTION_GONG,
        ActionLabelRange.ACTION_CONCEALED_GONG,
        ActionLabelRange.ACTION_ADD_GONG,
    ):
        return idx
    if ActionLabelRange.ACTION_DEFINE_QUE_BEG <= idx <= ActionLabelRange.ACTION_DEFINE_QUE_END:
        suit = idx - ActionLabelRange.ACTION_DEFINE_QUE_BEG
        return ActionLabelRange.ACTION_DEFINE_QUE_BEG + suit_perm[suit]
    if ActionLabelRange.ACTION_DISCARD_BEG <= idx <= ActionLabelRange.ACTION_DISCARD_END:
        tid = idx - ActionLabelRange.ACTION_DISCARD_BEG
        return ActionLabelRange.ACTION_DISCARD_BEG + permute_tile_id(tid, suit_perm)
    raise ValueError(f"Action id out of range [0, {ActionLabelRange.ACTION_VALID}): {action_id}")
