# coding=utf-8
"""Standalone inference bot (`laizi/bot.py`, analogous to `mortal/mortal.py`).

Provides both:
1. `LaiziBot`: clean Python API wrapping a trained checkpoint (or heuristic fallback)
   to act on `MahjongGame` states or JSON state payloads.
2. CLI JSON-line loop over stdin/stdout.
"""
import json
import os
import sys
from typing import Optional, Tuple

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import torch

import laizi.prelude  # noqa: F401
from laizi.config import get_config_path, load_toml
from laizi.engine import load_engine_from_spec
from laizi.game.DEF import ActionLabelRange, ActionType, decode_action
from laizi.game.game import MahjongGame
from laizi.state_encoder import encode_from_game


ACTION_TYPE_NAMES = {
    ActionType.ActionTypeDefineQue: "define_que",
    ActionType.ActionTypeDiscard: "discard",
    ActionType.ActionTypePong: "pong",
    ActionType.ActionTypeGong: "gong",
    ActionType.ActionTypeConcealedGong: "concealed_gong",
    ActionType.ActionTypeAddGong: "add_gong",
    ActionType.ActionTypeHu: "hu",
    ActionType.ActionTypePass: "pass",
}


class LaiziBot:
    def __init__(self, state_file: Optional[str] = None, device: str = "cpu"):
        if state_file:
            spec = {
                "type": "checkpoint",
                "fallback": "heuristic",
                "state_file": state_file,
                "device": device,
                "name": "mortal_laizi",
            }
        else:
            cfg = load_toml(get_config_path())
            spec = {
                "type": "checkpoint",
                "fallback": "heuristic",
                "state_file": cfg["control"]["best_state_file"],
                "device": device,
                "name": "mortal_laizi",
            }
        self.engine = load_engine_from_spec(spec, default_name="mortal_laizi")

    def act_on_obs(self, obs: np.ndarray, mask: np.ndarray) -> Tuple[int, dict]:
        actions, log_probs = self.engine.react_batch([obs], [mask])
        act_id = int(actions[0])
        if obs.shape[0] > 168 and obs[168, 0] > 0.5:
            return act_id, {
                "action_id": act_id,
                "type": "kan_select",
                "value": act_id - ActionLabelRange.ACTION_DISCARD_BEG,
                "log_prob": float(log_probs[0]),
            }
        act_type, act_val = decode_action(act_id)
        if act_val is None:
            if act_type in (ActionType.ActionTypePong, ActionType.ActionTypeGong):
                if obs[159].sum() > 0:
                    act_val = int(np.argmax(obs[159]))
            elif act_type == ActionType.ActionTypeConcealedGong and obs.shape[0] > 166:
                cands = np.flatnonzero(obs[166] > 0.5)
                if cands.size == 1:
                    act_val = int(cands[0])
            elif act_type == ActionType.ActionTypeAddGong and obs.shape[0] > 167:
                cands = np.flatnonzero(obs[167] > 0.5)
                if cands.size == 1:
                    act_val = int(cands[0])
        return act_id, {
            "action_id": act_id,
            "type": ACTION_TYPE_NAMES[act_type],
            "value": act_val,
            "log_prob": float(log_probs[0]),
        }

    def act_on_game(self, game: MahjongGame, player_id: Optional[int] = None) -> Tuple[int, dict]:
        obs, mask = encode_from_game(game, player_id=player_id)
        return self.act_on_obs(obs, mask)


def main():
    state_file = sys.argv[1] if len(sys.argv) > 1 else None
    bot = LaiziBot(state_file=state_file, device="cpu")
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        obs = np.asarray(req["obs"], dtype=np.float32)
        mask = np.asarray(req["mask"], dtype=bool)
        _, resp = bot.act_on_obs(obs, mask)
        print(json.dumps(resp), flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
