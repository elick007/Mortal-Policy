# coding=utf-8


class MahjongCard(object):
    __slots__ = ("runtime_id", "card_id", "user_id", "type", "trait")

    info = {
        "type": ["characters", "dots", "bamboo", "laizi"],
        "trait": ["1", "2", "3", "4", "5", "6", "7", "8", "9", "gui"],
    }

    def __init__(self, runtime_id, card_id=0, user_id=-1):
        """Initialize a physical mahjong tile."""
        self.runtime_id = runtime_id
        self.card_id = card_id
        self.user_id = user_id
        self.type = None
        self.trait = None

    def copy(self):
        card = MahjongCard(self.runtime_id, self.card_id, self.user_id)
        card.type = self.type
        card.trait = self.trait
        return card

    def set_user_id(self, user_id):
        self.user_id = user_id

    def get_user_id(self):
        return self.user_id

    def set_card_id(self, card_id):
        self.card_id = card_id

    def get_card_id(self):
        return self.card_id

    def get_str(self):
        return self.type + "-" + self.trait
