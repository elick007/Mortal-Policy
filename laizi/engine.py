# coding=utf-8
"""Batched policy inference engine and rule/random baselines for Two-Player Laizi Mahjong."""
import math
import os
import traceback
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.distributions import Categorical

from laizi.common import resolve_device
from laizi.game.DEF import (
    GUI_CARD_ID,
    ActionLabelRange,
    ActionType,
    encode_action,
)
from laizi.model import Brain, CategoricalPolicy


class LaiziMortalEngine:
    """Batched neural policy engine modeled on MortalEngine."""

    def __init__(
        self,
        brain: Brain,
        policy_net: CategoricalPolicy,
        *,
        version: int = 4,
        device: Optional[torch.device] = None,
        enable_amp: bool = False,
        enable_quick_eval: bool = True,
        explore_rate: float = 0.0,
        name: str = "mortal_laizi",
    ):
        self.engine_type = "mortal_laizi"
        self.device = resolve_device(device, default="cpu")
        self.brain = brain.to(self.device).eval()
        self.policy_net = policy_net.to(self.device).eval()
        self.version = version
        self.enable_amp = enable_amp and self.device.type == "cuda"
        self.enable_quick_eval = enable_quick_eval
        self.explore_rate = float(explore_rate)
        self.name = name

    def react_batch(
        self,
        obs_list: Sequence[np.ndarray],
        mask_list: Sequence[np.ndarray],
    ) -> Tuple[List[int], List[float]]:
        if not obs_list:
            return [], []
        try:
            with (
                torch.autocast(self.device.type, enabled=self.enable_amp),
                torch.inference_mode(),
            ):
                return self._react_batch(obs_list, mask_list)
        except Exception as ex:
            raise RuntimeError(f"{ex}\n{traceback.format_exc()}") from ex

    def _react_batch(
        self,
        obs_list: Sequence[np.ndarray],
        mask_list: Sequence[np.ndarray],
    ) -> Tuple[List[int], List[float]]:
        n = len(obs_list)
        actions_out = [0] * n
        log_probs_out = [0.0] * n
        eval_indices = []

        for i, mask in enumerate(mask_list):
            valid_idxs = np.flatnonzero(mask)
            if valid_idxs.size == 0:
                raise ValueError("Empty legal action mask encountered in react_batch")
            if self.enable_quick_eval and valid_idxs.size == 1:
                actions_out[i] = int(valid_idxs[0])
                log_probs_out[i] = 0.0
            else:
                eval_indices.append(i)

        if not eval_indices:
            return actions_out, log_probs_out

        obs_batch = torch.as_tensor(
            np.stack([obs_list[i] for i in eval_indices], axis=0),
            dtype=torch.float32,
            device=self.device,
        )
        mask_batch = torch.as_tensor(
            np.stack([mask_list[i] for i in eval_indices], axis=0),
            dtype=torch.bool,
            device=self.device,
        )

        phi = self.brain(obs_batch)
        logits = self.policy_net.forward_logits(phi, mask_batch)
        logits_f32 = logits.float()
        dist = Categorical(logits=logits_f32)
        greedy = logits_f32.argmax(dim=-1)

        if self.explore_rate <= 0.0:
            chosen = greedy
            chosen_logp = torch.zeros_like(chosen, dtype=torch.float32)
        elif self.explore_rate >= 1.0:
            chosen = dist.sample()
            chosen_logp = dist.log_prob(chosen)
        else:
            bsz = logits_f32.shape[0]
            eps = self.explore_rate
            is_greedy = (
                torch.full((bsz,), 1.0 - eps, device=self.device)
                .bernoulli()
                .to(torch.bool)
            )
            chosen = torch.where(is_greedy, greedy, dist.sample())
            policy_logp = dist.log_prob(chosen)
            log_eps_p = policy_logp + math.log(eps)
            log_one_minus_eps = torch.full_like(log_eps_p, math.log(1.0 - eps))
            greedy_behav_logp = torch.logaddexp(log_one_minus_eps, log_eps_p)
            chosen_logp = torch.where(chosen == greedy, greedy_behav_logp, log_eps_p)

        chosen_list = chosen.tolist()
        logp_list = chosen_logp.tolist()

        for local_i, orig_i in enumerate(eval_indices):
            actions_out[orig_i] = int(chosen_list[local_i])
            log_probs_out[orig_i] = float(logp_list[local_i])

        return actions_out, log_probs_out


class RandomLaiziEngine:
    """Uniform random legal-action baseline."""

    def __init__(self, seed: int = 42, name: str = "random"):
        self.engine_type = "random"
        self.rng = np.random.RandomState(seed)
        self.name = name

    def react_batch(
        self,
        obs_list: Sequence[np.ndarray],
        mask_list: Sequence[np.ndarray],
    ) -> Tuple[List[int], List[float]]:
        actions = []
        log_probs = []
        for mask in mask_list:
            valid = np.flatnonzero(mask)
            choice = int(valid[self.rng.randint(0, valid.size)])
            actions.append(choice)
            log_probs.append(-math.log(float(valid.size)))
        return actions, log_probs


class HeuristicLaiziEngine:
    """Fast rule-based baseline for Two-Player Laizi Mahjong.

    - DefineQue: selects the suit with the fewest tiles & weakest connectivity.
    - Play/Response: always takes Hu; takes Kongs; takes Pong when already <=2 suits and holding pairs;
      discards que tiles first, otherwise discards the most isolated non-laizi tile.
    """

    def __init__(self, name: str = "heuristic"):
        self.engine_type = "heuristic"
        self.name = name

    @staticmethod
    def _hand_counts_from_obs(obs: np.ndarray) -> np.ndarray:
        # Channels 4..7 store thermometer encoding of own hand counts
        return obs[4:8].sum(axis=0).round().astype(np.int32)

    @classmethod
    def _choose_action(cls, obs: np.ndarray, mask: np.ndarray) -> int:
        # 2nd-step kan-select mode (ch 168 == 1.0): reuse discard slots 9..35
        if obs.shape[0] > 168 and obs[168, 0] > 0.5:
            valid_sel = np.flatnonzero(
                mask[ActionLabelRange.ACTION_DISCARD_BEG : ActionLabelRange.ACTION_DISCARD_END + 1]
            )
            if valid_sel.size > 0:
                return int(ActionLabelRange.ACTION_DISCARD_BEG + valid_sel[0])

        if mask[ActionLabelRange.ACTION_HU]:
            return ActionLabelRange.ACTION_HU

        counts = cls._hand_counts_from_obs(obs)

        # Define Que phase
        if obs[8, 0] > 0.5:
            best_suit = 0
            best_score = (999, 999)
            for suit in (0, 1, 2):
                act_id = encode_action(ActionType.ActionTypeDefineQue, suit)
                if not mask[act_id]:
                    continue
                sc = counts[suit * 9 : suit * 9 + 9]
                tile_sum = int(sc.sum())
                synergy = int((sc >= 2).sum() * 2 + (sc[:-1] * sc[1:] > 0).sum())
                cand = (tile_sum, synergy)
                if cand < best_score:
                    best_score = cand
                    best_suit = suit
            return encode_action(ActionType.ActionTypeDefineQue, best_suit)

        # Kongs (concealed, add, direct)
        for kong_act in (
            ActionLabelRange.ACTION_CONCEALED_GONG,
            ActionLabelRange.ACTION_ADD_GONG,
            ActionLabelRange.ACTION_GONG,
        ):
            if mask[kong_act]:
                return kong_act

        # Pong response
        if mask[ActionLabelRange.ACTION_PONG]:
            focus_tid = int(np.argmax(obs[159])) if obs[159].sum() > 0 else -1
            que_mask = obs[9] > 0.5
            has_que = bool((counts[:27] * que_mask[:27]).sum() > 0)
            if not has_que and 0 <= focus_tid < 27 and counts[focus_tid] == 2:
                return ActionLabelRange.ACTION_PONG
            if mask[ActionLabelRange.ACTION_PASS]:
                return ActionLabelRange.ACTION_PASS

        # Discard choice (normal tiles 0..26)
        disc_beg = ActionLabelRange.ACTION_DISCARD_BEG
        disc_end = ActionLabelRange.ACTION_DISCARD_END
        valid_discards = np.flatnonzero(mask[disc_beg : disc_end + 1])
        if valid_discards.size > 0:
            best_tid = int(valid_discards[0])
            best_keep_val = 1e9
            for tid in valid_discards:
                tid = int(tid)
                if tid == GUI_CARD_ID:
                    continue
                suit = tid // 9
                rank = tid % 9
                c = int(counts[tid])
                val = 0.0
                if c >= 3:
                    val += 8.0
                elif c == 2:
                    val += 4.5
                if rank - 1 >= 0 and counts[suit * 9 + rank - 1] > 0:
                    val += 2.2
                if rank + 1 < 9 and counts[suit * 9 + rank + 1] > 0:
                    val += 2.2
                if rank - 2 >= 0 and counts[suit * 9 + rank - 2] > 0:
                    val += 1.0
                if rank + 2 < 9 and counts[suit * 9 + rank + 2] > 0:
                    val += 1.0
                if 2 <= rank <= 6:
                    val += 0.4
                elif rank in (1, 7):
                    val += 0.2
                if val < best_keep_val:
                    best_keep_val = val
                    best_tid = tid
            return disc_beg + best_tid

        if mask[ActionLabelRange.ACTION_PASS]:
            return ActionLabelRange.ACTION_PASS
        return int(np.flatnonzero(mask)[0])

    def react_batch(
        self,
        obs_list: Sequence[np.ndarray],
        mask_list: Sequence[np.ndarray],
    ) -> Tuple[List[int], List[float]]:
        actions = [self._choose_action(o, m) for o, m in zip(obs_list, mask_list)]
        return actions, [0.0] * len(actions)


def load_engine_from_spec(spec_cfg: dict, default_name: str = "baseline"):
    """Instantiate an engine from a config section (`checkpoint` | `heuristic` | `random`)."""
    eng_type = spec_cfg.get("type", "heuristic").lower()
    name = spec_cfg.get("name", default_name)

    if eng_type == "checkpoint":
        state_file = spec_cfg.get("state_file", "")
        if not state_file or not os.path.exists(state_file):
            fallback = spec_cfg.get("fallback", "")
            if fallback:
                return load_engine_from_spec({"type": fallback, "name": fallback}, default_name=name)
            raise FileNotFoundError(f"Checkpoint file not found for engine {name!r}: {state_file}")

        device = resolve_device(spec_cfg.get("device"), default="cpu")
        state = torch.load(state_file, weights_only=False, map_location="cpu")
        saved_cfg = state.get("config", {})
        version = saved_cfg.get("control", {}).get("version", 4)
        resnet_cfg = saved_cfg.get("resnet", {"conv_channels": 256, "num_blocks": 16, "norm": "GN"})
        brain = Brain(
            version=version,
            conv_channels=resnet_cfg["conv_channels"],
            num_blocks=resnet_cfg["num_blocks"],
            Norm=resnet_cfg.get("norm", "GN"),
        ).eval()
        policy_net = CategoricalPolicy().eval()
        brain.load_state_dict(state["mortal"])
        policy_key = "policy_net" if "policy_net" in state else "current_dqn"
        policy_net.load_state_dict(state[policy_key])
        if spec_cfg.get("enable_compile", False):
            brain.compile()
            policy_net.compile()
        return LaiziMortalEngine(
            brain,
            policy_net,
            version=version,
            device=device,
            enable_amp=spec_cfg.get("enable_amp", False),
            explore_rate=spec_cfg.get("explore_rate", 0.0),
            name=name,
        )

    if eng_type == "heuristic":
        return HeuristicLaiziEngine(name=name)
    if eng_type == "random":
        return RandomLaiziEngine(seed=spec_cfg.get("seed", 42), name=name)
    raise ValueError(f"Unsupported engine type in config: {eng_type!r}")
