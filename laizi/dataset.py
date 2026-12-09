# coding=utf-8
"""Dataset index builder, JSON replay parser (`laizi_data`), and online rollout loader."""
import glob as glob_mod
import json
import os
import random
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import IterableDataset

from laizi.game.DEF import (
    SUIT_PERMUTATIONS,
    ActionLabelRange,
    ActionType,
    encode_action,
    encode_kan_select_tile,
)
from laizi.game.utils import encode_raw_laizi_card
from laizi.state_encoder import ReplayStateTracker, permute_sample

EXCHANGE_MODES = ("post", "filter")
VALID_REALIZED_OPS = frozenset({1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 60})


def has_exchange_three(document: dict) -> bool:
    if 20 in (document.get("m_playtype") or ()):
        return True
    for op in document.get("m_oper") or ():
        if isinstance(op, (list, tuple)) and len(op) > 1 and op[1] == 58:
            return True
    return False


def is_valid_laizi_round(document: dict, exchange_mode: str = "post") -> bool:
    if exchange_mode not in EXCHANGE_MODES:
        raise ValueError(f"Unsupported exchange_mode: {exchange_mode!r}")
    if not isinstance(document, dict):
        return False
    if document.get("m_state") != 181:
        return False
    if document.get("m_card2") or document.get("m_card3"):
        return False
    zhuang = document.get("m_zhuang")
    if zhuang not in (0, 1):
        return False
    c0 = document.get("m_card0") or []
    c1 = document.get("m_card1") or []
    if len(c0) != (14 if zhuang == 0 else 13) or len(c1) != (14 if zhuang == 1 else 13):
        return False
    rst = document.get("m_rst")
    if not isinstance(rst, dict) or rst.get("m_result") == 3:
        return False
    if exchange_mode == "filter" and has_exchange_three(document):
        return False
    return True


def parse_laizi_round(
    document: dict,
    *,
    exchange_mode: str = "post",
    skip_single_action: bool = True,
    target_seats: Sequence[int] = (0, 1),
) -> List[Tuple[np.ndarray, int, np.ndarray, float, float, float]]:
    """Parse one `laizi_data` round dict into unified transition tuples:

        (obs, action_id, mask, round_return, duplicate_diff, behavior_log_prob)
    """
    if not is_valid_laizi_round(document, exchange_mode=exchange_mode):
        return []

    zhuang = int(document["m_zhuang"])
    try:
        hand0 = [encode_raw_laizi_card(c) for c in document["m_card0"]]
        hand1 = [encode_raw_laizi_card(c) for c in document["m_card1"]]
    except Exception:
        return []

    tracker = ReplayStateTracker(zhuang, hand0, hand1)
    que_choices = {}
    realized_events = []
    play_started = False

    for op in document.get("m_oper") or ():
        if not isinstance(op, (list, tuple)) or len(op) < 3:
            continue
        who, opt_type, cards = op[0], op[1], op[2]
        if opt_type in (61, 65):  # dissolved room
            return []
        if opt_type == 52:
            continue
        if opt_type == 58:
            if exchange_mode == "filter" or play_started or who not in (0, 1):
                return []
            try:
                tracker.seats[who].apply_exchange_three(cards)
            except Exception:
                return []
            continue
        if opt_type == 57:
            if play_started or who not in (0, 1) or not cards:
                return []
            suit = int(cards[0][0]) - 1
            if suit not in (0, 1, 2):
                return []
            que_choices[who] = suit
            continue
        if opt_type in (21, 22):
            continue

        play_started = True
        if opt_type == 9:
            realized_events.append((who, 9, -1))
            break
        if opt_type not in VALID_REALIZED_OPS or who not in (0, 1) or not cards:
            continue
        try:
            tile_id = encode_raw_laizi_card(cards[0])
        except Exception:
            return []
        realized_events.append((who, opt_type, tile_id))

    if len(que_choices) != 2:
        return []

    rst = document["m_rst"]
    base_score = float(document.get("m_baseScore") or rst.get("m_baseScore") or 1.0)
    if base_score <= 0:
        base_score = 1.0
    raw_scores = rst.get("m_score") or [0, 0]
    if len(raw_scores) < 2:
        return []
    returns = (float(raw_scores[0]) / base_score, float(raw_scores[1]) / base_score)

    seat_set = set(target_seats)
    samples: List[Tuple[np.ndarray, int, np.ndarray, float, float, float]] = []

    def maybe_record(seat: int, obs: np.ndarray, act_id: int, mask: np.ndarray) -> bool:
        if not (0 <= act_id < len(mask)) or not mask[act_id]:
            return False
        if seat in seat_set and (not skip_single_action or int(mask.sum()) > 1):
            samples.append((obs, int(act_id), mask, returns[seat], returns[seat], 0.0))
        return True

    # 1. Define Que decisions (before revealing opponent's que)
    for seat in (zhuang, 1 - zhuang):
        obs, mask = tracker.encode_define_que(seat)
        act_id = encode_action(ActionType.ActionTypeDefineQue, que_choices[seat])
        if not maybe_record(seat, obs, act_id, mask):
            return []

    for seat in (zhuang, 1 - zhuang):
        tracker.seats[seat].define_que(que_choices[seat])
        tracker.action_recorder.append((seat, ActionType.ActionTypeDefineQue, que_choices[seat]))

    # 2. Play phase transitions
    def handle_self_turn(actor: int, next_ev) -> bool:
        obs, mask, can_hu, ankan_tiles, addkan_tiles = tracker.encode_self_turn(actor)
        n_who, n_code, n_tile = next_ev if next_ev is not None else (-1, -1, -1)
        kan_select_info = None
        if n_who == actor and n_code == 8:
            act_id = ActionLabelRange.ACTION_HU
        elif n_who == actor and n_code in (13, 3):
            if n_tile not in ankan_tiles:
                return False
            act_id = ActionLabelRange.ACTION_CONCEALED_GONG
            if len(ankan_tiles) > 1:
                kan_select_info = (ActionType.ActionTypeConcealedGong, n_tile)
        elif (n_who == actor and n_code in (11, 4)) or (n_who == 1 - actor and n_code == 60):
            if n_tile not in addkan_tiles:
                return False
            act_id = ActionLabelRange.ACTION_ADD_GONG
            if len(addkan_tiles) > 1:
                kan_select_info = (ActionType.ActionTypeAddGong, n_tile)
        elif n_who == actor and n_code == 2:
            if n_tile < 0 or n_tile >= 27:
                return False
            act_id = encode_action(ActionType.ActionTypeDiscard, n_tile)
        else:
            return False

        if not maybe_record(actor, obs, act_id, mask):
            return False

        if kan_select_info is not None:
            kan_type, chosen_tile = kan_select_info
            obs2, mask2 = tracker.encode_kan_select(actor, kan_type, ankan_tiles, addkan_tiles)
            act2 = encode_kan_select_tile(chosen_tile)
            if not maybe_record(actor, obs2, act2, mask2):
                return False

        if can_hu and act_id != ActionLabelRange.ACTION_HU:
            tracker.record_passed_hu(actor, extra_tile=None, rob_kong=False)
        if n_who == actor and n_code == 2 and addkan_tiles:
            tracker.record_passed_gongs(actor, addkan_tiles)
        return True

    def handle_discard_response(discarder: int, tile_id: int, next_ev) -> bool:
        resp = 1 - discarder
        enc = tracker.encode_discard_response(resp, tile_id)
        if enc is None:
            return True
        obs, mask, can_hu, can_dkan = enc
        n_who, n_code, _ = next_ev if next_ev is not None else (-1, -1, -1)
        if n_who == resp and n_code == 7:
            act_id = ActionLabelRange.ACTION_HU
        elif n_who == resp and n_code == 5:
            act_id = ActionLabelRange.ACTION_PONG
        elif n_who == resp and n_code == 6:
            act_id = ActionLabelRange.ACTION_GONG
        else:
            act_id = ActionLabelRange.ACTION_PASS

        if not maybe_record(resp, obs, act_id, mask):
            return False

        took_pon = n_who == resp and n_code == 5
        took_dkan = n_who == resp and n_code == 6
        if can_hu and act_id != ActionLabelRange.ACTION_HU and not took_pon:
            tracker.record_passed_hu(resp, extra_tile=tile_id, rob_kong=False)
        if can_dkan and not took_dkan and act_id != ActionLabelRange.ACTION_HU:
            tracker.record_passed_gongs(resp, [tile_id])
        if act_id == ActionLabelRange.ACTION_PASS:
            tracker.apply_pass(resp, tile_id)
        return True

    if not handle_self_turn(zhuang, realized_events[0] if realized_events else None):
        return []

    num_evs = len(realized_events)
    for idx, (who, opt_type, tile_id) in enumerate(realized_events):
        nxt = realized_events[idx + 1] if idx + 1 < num_evs else None
        if opt_type == 9:
            break
        elif opt_type == 1:
            tracker.apply_draw(who, tile_id)
            if not handle_self_turn(who, nxt):
                return []
        elif opt_type == 2:
            tracker.apply_discard(who, tile_id)
            if not handle_discard_response(who, tile_id, nxt):
                return []
        elif opt_type == 5:
            tracker.apply_pong(who, tile_id)
            if not handle_self_turn(who, nxt):
                return []
        elif opt_type == 6:
            tracker.apply_direct_kong(who, tile_id)
        elif opt_type in (13, 3):
            tracker.apply_concealed_kong(who, tile_id)
        elif opt_type in (11, 4):
            tracker.apply_add_kong(who, tile_id)
            resp = 1 - who
            rob_enc = tracker.encode_rob_kong_response(resp, tile_id)
            if rob_enc is not None:
                obs, mask = rob_enc
                if not maybe_record(resp, obs, ActionLabelRange.ACTION_PASS, mask):
                    return []
                tracker.record_passed_hu(resp, extra_tile=tile_id, rob_kong=True)
                tracker.apply_pass(resp, tile_id)
        elif opt_type == 60:
            konger = 1 - who
            tracker.apply_add_kong(konger, tile_id)
            rob_enc = tracker.encode_rob_kong_response(who, tile_id)
            if rob_enc is None:
                return []
            obs, mask = rob_enc
            if not maybe_record(who, obs, ActionLabelRange.ACTION_HU, mask):
                return []
            break
        elif opt_type in (7, 8):
            break

    return samples


def load_samples_from_file(
    filepath: str,
    *,
    exchange_mode: str = "post",
    skip_single_action: bool = True,
    suit_perm: Tuple[int, int, int] = (0, 1, 2),
) -> List[Tuple[np.ndarray, int, np.ndarray, float, float, float]]:
    """Load transitions from either an offline `.json` replay file or an online `.npz` rollout shard."""
    if filepath.endswith(".npz"):
        with np.load(filepath, allow_pickle=False) as data:
            obs_arr = data["obs"].astype(np.float32)
            act_arr = data["actions"].astype(np.int64)
            mask_arr = data["masks"].astype(bool)
            ret_arr = data["returns"].astype(np.float32)
            dup_arr = data["duplicate_diffs"].astype(np.float32)
            logp_arr = data["log_probs"].astype(np.float32)

        out = []
        for i in range(obs_arr.shape[0]):
            mask = mask_arr[i]
            if skip_single_action and int(mask.sum()) <= 1:
                continue
            obs, act, mask_p = permute_sample(obs_arr[i], int(act_arr[i]), mask, suit_perm)
            out.append((obs, act, mask_p, float(ret_arr[i]), float(dup_arr[i]), float(logp_arr[i])))
        return out

    try:
        with open(filepath, "r", encoding="utf-8-sig") as f:
            rounds = json.load(f)
    except Exception:
        return []

    if isinstance(rounds, dict):
        rounds = [rounds]
    if not isinstance(rounds, list):
        return []

    out = []
    for doc in rounds:
        round_samples = parse_laizi_round(
            doc,
            exchange_mode=exchange_mode,
            skip_single_action=skip_single_action,
        )
        if suit_perm == (0, 1, 2):
            out.extend(round_samples)
        else:
            for obs, act, mask, ret, dup, logp in round_samples:
                obs_p, act_p, mask_p = permute_sample(obs, act, mask, suit_perm)
                out.append((obs_p, act_p, mask_p, ret, dup, logp))
    return out


def build_or_load_file_index(dataset_cfg: dict) -> Tuple[List[str], List[str]]:
    """Build or load deterministic train/val file lists from `config['dataset']`."""
    file_index_path = dataset_cfg.get("file_index", "")
    max_files = int(dataset_cfg.get("max_files", 0) or 0)
    val_ratio = float(dataset_cfg.get("val_ratio", 0.05))
    seed = int(dataset_cfg.get("seed", 42))

    if file_index_path and os.path.exists(file_index_path):
        idx = torch.load(file_index_path, weights_only=True)
        train_files = list(idx["train_files"])
        val_files = list(idx["val_files"])
        if max_files > 0:
            train_files = train_files[:max_files]
            val_files = val_files[: max(1, int(max_files * val_ratio))]
        return train_files, val_files

    files: List[str] = []
    globs = dataset_cfg.get("globs") or []
    for pat in globs:
        files.extend(glob_mod.glob(pat, recursive=True))
    if not files and dataset_cfg.get("data_dir"):
        data_dir = dataset_cfg["data_dir"]
        if os.path.isdir(data_dir):
            files = [
                os.path.join(data_dir, fn)
                for fn in os.listdir(data_dir)
                if fn.endswith(".json")
            ]

    files = sorted(set(files))
    rng = random.Random(seed)
    rng.shuffle(files)
    if max_files > 0:
        files = files[:max_files]

    if len(files) <= 1 or val_ratio <= 0.0:
        train_files = files
        val_files = files[:1]
    else:
        val_count = max(1, int(round(len(files) * val_ratio)))
        val_files = files[:val_count]
        train_files = files[val_count:]

    if file_index_path:
        parent = os.path.dirname(os.path.abspath(file_index_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save({"train_files": train_files, "val_files": val_files}, file_index_path)

    return train_files, val_files


class LaiziFileDatasetsIter(IterableDataset):
    """Streaming multi-worker dataset modeled on Mortal's `FileDatasetsIter`."""

    def __init__(
        self,
        file_list: Sequence[str],
        *,
        exchange_mode: str = "post",
        skip_single_action: bool = True,
        file_batch_size: int = 32,
        reserve_ratio: float = 0.1,
        shuffle_buffer_size: int = 4096,
        num_epochs: int = 1,
        enable_augmentation: bool = False,
        augmented_first: bool = False,
        shuffle: bool = True,
        seed: int = 42,
        start_pass: int = 0,
        start_file_idx: int = 0,
        start_skip_samples: int = 0,
        return_progress: bool = False,
    ):
        super().__init__()
        self.file_list = list(file_list)
        self.exchange_mode = exchange_mode
        self.skip_single_action = skip_single_action
        self.file_batch_size = max(1, int(file_batch_size))
        self.reserve_ratio = max(0.0, min(0.9, float(reserve_ratio)))
        self.shuffle_buffer_size = max(1, int(shuffle_buffer_size))
        self.num_epochs = max(1, int(num_epochs))
        self.enable_augmentation = bool(enable_augmentation)
        self.augmented_first = bool(augmented_first)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.start_pass = max(0, int(start_pass))
        self.start_file_idx = max(0, int(start_file_idx))
        self.start_skip_samples = max(0, int(start_skip_samples))
        self.return_progress = bool(return_progress)

    def total_passes(self) -> int:
        return self.num_epochs * (2 if self.enable_augmentation else 1)

    def _pass_is_augmented(self, pass_idx: int) -> bool:
        if not self.enable_augmentation:
            return False
        if pass_idx % 2 == 0:
            return self.augmented_first
        return not self.augmented_first

    def _build_pass_files(self, pass_idx: int) -> List[str]:
        files = list(self.file_list)
        if self.shuffle:
            pass_rng = random.Random(self.seed + pass_idx * 100003)
            pass_rng.shuffle(files)
        return files

    def _iter_pass(
        self,
        worker_indexed_files: List[Tuple[int, str]],
        *,
        worker_id: int,
        pass_idx: int,
        augmented: bool,
        skip_samples: int = 0,
    ) -> Iterable:
        buffer: List[Tuple[Tuple[np.ndarray, int, np.ndarray, float, float, float], int]] = []
        non_id_perms = SUIT_PERMUTATIONS[1:]
        remaining_skip = max(0, int(skip_samples))

        for start_idx in range(0, len(worker_indexed_files), self.file_batch_size):
            old_size = len(buffer)
            chunk = worker_indexed_files[start_idx : start_idx + self.file_batch_size]
            chunk_first_file_idx = chunk[0][0]
            chunk_rng = random.Random(
                self.seed
                + pass_idx * 100003
                + worker_id * 10007
                + chunk_first_file_idx * 31
            )
            for _, fp in chunk:
                perm = chunk_rng.choice(non_id_perms) if augmented else (0, 1, 2)
                samples = load_samples_from_file(
                    fp,
                    exchange_mode=self.exchange_mode,
                    skip_single_action=self.skip_single_action,
                    suit_perm=perm,
                )
                for s in samples:
                    buffer.append((s, chunk_first_file_idx))

            buf_size = len(buffer)
            if buf_size == 0:
                continue
            reserved = int((buf_size - old_size) * self.reserve_ratio) if self.shuffle else 0
            reserved = max(0, min(reserved, buf_size - 1))
            if self.shuffle:
                chunk_rng.shuffle(buffer)
            safe_file_idx = min(chunk_start for _, chunk_start in buffer)
            to_yield = buffer[reserved:]
            if remaining_skip > 0:
                if remaining_skip >= len(to_yield):
                    remaining_skip -= len(to_yield)
                    to_yield = []
                else:
                    to_yield = to_yield[remaining_skip:]
                    remaining_skip = 0
            if to_yield:
                if self.return_progress:
                    for sample, _ in to_yield:
                        yield (*sample, worker_id, pass_idx, safe_file_idx)
                else:
                    for sample, _ in to_yield:
                        yield sample
            del buffer[reserved:]

        if buffer:
            if self.shuffle:
                tail_rng = random.Random(
                    self.seed + pass_idx * 100003 + worker_id * 10007 + 99991
                )
                tail_rng.shuffle(buffer)
            safe_file_idx = min(chunk_start for _, chunk_start in buffer)
            to_yield = buffer
            if remaining_skip > 0:
                if remaining_skip >= len(to_yield):
                    remaining_skip -= len(to_yield)
                    to_yield = []
                else:
                    to_yield = to_yield[remaining_skip:]
                    remaining_skip = 0
            if to_yield:
                if self.return_progress:
                    for sample, _ in to_yield:
                        yield (*sample, worker_id, pass_idx, safe_file_idx)
                else:
                    for sample, _ in to_yield:
                        yield sample
            buffer.clear()

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers

        total = self.total_passes()
        for pass_idx in range(self.start_pass, total):
            pass_files = self._build_pass_files(pass_idx)
            pass_start = self.start_file_idx if pass_idx == self.start_pass else 0
            indexed = list(enumerate(pass_files))[pass_start:]
            worker_indexed = indexed[worker_id::num_workers]
            if not worker_indexed:
                continue
            worker_skip = 0
            if pass_idx == self.start_pass and self.start_skip_samples > 0:
                worker_skip = self.start_skip_samples // num_workers + (
                    1 if worker_id < (self.start_skip_samples % num_workers) else 0
                )
            yield from self._iter_pass(
                worker_indexed,
                worker_id=worker_id,
                pass_idx=pass_idx,
                augmented=self._pass_is_augmented(pass_idx),
                skip_samples=worker_skip,
            )


def worker_init_fn(worker_id: int) -> None:
    seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(seed)
    random.seed(seed)
