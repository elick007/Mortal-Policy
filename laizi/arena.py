# coding=utf-8
"""Batched Duplicate-Deal OneVsOne Arena and Statistics for Two-Player Laizi Mahjong."""
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from laizi.game.calculate_fan import calculate_fan
from laizi.game.dealer import MahjongDealer
from laizi.game.game import MahjongGame
from laizi.state_encoder import encode_from_game


@dataclass
class LaiziStat:
    games: int
    pairs: int
    avg_score: float
    pair_avg_score: float
    pair_se: float
    ci95: float
    win_rate: float
    draw_rate: float
    loss_rate: float
    pair_win_rate: float
    zimo_rate: float
    ron_rate: float
    rob_kong_rate: float
    dianpao_rate: float
    furo_rate: float
    avg_win_fan: float
    avg_turns: float

    def summary_str(self) -> str:
        return (
            f"games={self.games} ({self.pairs} dup-pairs) | "
            f"net={self.avg_score:+.3f} ± {self.ci95:.3f} pt/g | "
            f"W/D/L={self.win_rate:.1%}/{self.draw_rate:.1%}/{self.loss_rate:.1%} "
            f"(pairW={self.pair_win_rate:.1%}) | "
            f"zimo={self.zimo_rate:.1%} ron={self.ron_rate:.1%} dianpao={self.dianpao_rate:.1%} "
            f"furo={self.furo_rate:.1%} fan={self.avg_win_fan:.2f}"
        )


class _ActiveSlot:
    __slots__ = (
        "seed_idx",
        "split_idx",
        "challenger_seat",
        "game",
        "turns",
        "traj_obs",
        "traj_actions",
        "traj_masks",
        "traj_log_probs",
    )

    def __init__(self, seed_idx: int, split_idx: int, challenger_seat: int, initial_deck):
        self.seed_idx = seed_idx
        self.split_idx = split_idx  # 0 = challenger Seat 0, 1 = challenger Seat 1
        self.challenger_seat = challenger_seat
        self.game = MahjongGame(allow_step_back=False, light_state=True)
        self.game.init_game(reset_deck=False, initial_deck=initial_deck, dealer_id=0)
        self.turns = 0
        self.traj_obs: List[np.ndarray] = []
        self.traj_actions: List[int] = []
        self.traj_masks: List[np.ndarray] = []
        self.traj_log_probs: List[float] = []


class OneVsOne:
    """Duplicate-deal 1v1 arena modeled on Mortal's `OneVsThree`."""

    def __init__(
        self,
        *,
        parallel_envs: int = 64,
        log_dir: Optional[str] = None,
        record_challenger_trajectories: bool = False,
        shard_games: int = 32,
    ):
        self.parallel_envs = max(1, int(parallel_envs))
        self.log_dir = log_dir
        self.record_challenger_trajectories = bool(record_challenger_trajectories)
        self.shard_games = max(2, int(shard_games))

    @staticmethod
    def _make_seeded_deck(seed: int):
        rng = np.random.RandomState(int(seed) % (2**32))
        dealer = MahjongDealer(np_random=rng, reset_deck=True)
        return dealer.deck

    def py_vs_py(
        self,
        *,
        challenger,
        champion,
        seed_start: int,
        seed_count: int,
    ) -> Tuple[LaiziStat, List[str]]:
        seed_count = max(1, int(seed_count))
        if self.log_dir and self.record_challenger_trajectories:
            os.makedirs(self.log_dir, exist_ok=True)

        # Queue of (seed_idx, split_idx, challenger_seat, deck)
        task_queue = []
        for s_offset in range(seed_count):
            deck = self._make_seeded_deck(seed_start + s_offset)
            task_queue.append((s_offset, 0, 0, deck))
            task_queue.append((s_offset, 1, 1, deck))

        next_task_ptr = 0
        total_tasks = len(task_queue)
        active: List[_ActiveSlot] = []

        # Per-seed pair results: seed_idx -> {0: record_dict, 1: record_dict}
        pair_records: Dict[int, Dict[int, dict]] = {}
        completed_pairs = 0
        saved_files: List[str] = []
        shard_buf = {
            "obs": [],
            "actions": [],
            "masks": [],
            "returns": [],
            "duplicate_diffs": [],
            "log_probs": [],
            "games_in_shard": 0,
            "shard_id": 0,
        }

        # Aggregate stat counters
        wins = 0
        draws = 0
        losses = 0
        zimos = 0
        rons = 0
        rob_kongs = 0
        dianpaos = 0
        furos = 0
        win_fan_sum = 0.0
        win_fan_cnt = 0
        total_turns = 0
        chal_scores = []
        pair_means = []

        def flush_shard(force: bool = False) -> None:
            if not (self.log_dir and self.record_challenger_trajectories):
                return
            if not shard_buf["obs"]:
                return
            if not force and shard_buf["games_in_shard"] < self.shard_games:
                return
            fname = os.path.join(
                self.log_dir,
                f"rollout_{seed_start}_{shard_buf['shard_id']:04d}.npz",
            )
            np.savez_compressed(
                fname,
                obs=np.stack(shard_buf["obs"], axis=0).astype(np.float32),
                actions=np.asarray(shard_buf["actions"], dtype=np.int64),
                masks=np.stack(shard_buf["masks"], axis=0).astype(bool),
                returns=np.asarray(shard_buf["returns"], dtype=np.float32),
                duplicate_diffs=np.asarray(shard_buf["duplicate_diffs"], dtype=np.float32),
                log_probs=np.asarray(shard_buf["log_probs"], dtype=np.float32),
            )
            saved_files.append(fname)
            shard_buf["obs"].clear()
            shard_buf["actions"].clear()
            shard_buf["masks"].clear()
            shard_buf["returns"].clear()
            shard_buf["duplicate_diffs"].clear()
            shard_buf["log_probs"].clear()
            shard_buf["games_in_shard"] = 0
            shard_buf["shard_id"] += 1

        def finalize_slot(slot: _ActiveSlot) -> None:
            nonlocal wins, draws, losses, zimos, rons, rob_kongs, dianpaos, furos
            nonlocal win_fan_sum, win_fan_cnt, total_turns, completed_pairs

            game = slot.game
            c_seat = slot.challenger_seat
            o_seat = 1 - c_seat
            payoffs = game.get_payoffs()
            c_score = float(payoffs[c_seat])
            o_score = float(payoffs[o_seat])

            chal_scores.append(c_score)
            total_turns += slot.turns

            if c_score > 0:
                wins += 1
            elif c_score < 0:
                losses += 1
            else:
                draws += 1

            me_p = game.players[c_seat]
            if me_p.pile or me_p.hidden_pile:
                furos += 1

            winner = game.round.winner
            if winner == c_seat:
                full_state = game.round.get_state(game.players, game.dealer, c_seat, light=False)
                _, _, _, s_info = calculate_fan(full_state, c_seat, game.game_id)
                win_fan_sum += float(s_info["fan"])
                win_fan_cnt += 1
                if me_p.is_rob_the_gong:
                    rob_kongs += 1
                elif game.round.is_self_drawn:
                    zimos += 1
                else:
                    rons += 1
            elif winner == o_seat and not game.round.is_self_drawn:
                dianpaos += 1

            rec = {
                "payoffs": (float(payoffs[0]), float(payoffs[1])),
                "chal_seat": c_seat,
                "chal_score": c_score,
                "opp_score": o_score,
                "traj_obs": slot.traj_obs,
                "traj_actions": slot.traj_actions,
                "traj_masks": slot.traj_masks,
                "traj_log_probs": slot.traj_log_probs,
            }
            bucket = pair_records.setdefault(slot.seed_idx, {})
            bucket[slot.split_idx] = rec

            if len(bucket) == 2:
                rec_a = bucket[0]  # challenger Seat 0, champion Seat 1
                rec_b = bucket[1]  # champion Seat 0, challenger Seat 1
                pair_mean = 0.5 * (rec_a["chal_score"] + rec_b["chal_score"])
                pair_means.append(pair_mean)
                completed_pairs += 1

                if self.record_challenger_trajectories:
                    # Exact duplicate control variate on matched seat & initial deal:
                    # Seat 0 diff: R_chal(seed, 0) - R_cham(seed, 0)
                    diff_a = rec_a["payoffs"][0] - rec_b["payoffs"][0]
                    # Seat 1 diff: R_chal(seed, 1) - R_cham(seed, 1)
                    diff_b = rec_b["payoffs"][1] - rec_a["payoffs"][1]

                    for r_item, d_val in ((rec_a, diff_a), (rec_b, diff_b)):
                        m_len = len(r_item["traj_obs"])
                        if m_len > 0:
                            shard_buf["obs"].extend(r_item["traj_obs"])
                            shard_buf["actions"].extend(r_item["traj_actions"])
                            shard_buf["masks"].extend(r_item["traj_masks"])
                            shard_buf["returns"].extend([r_item["chal_score"]] * m_len)
                            shard_buf["duplicate_diffs"].extend([d_val] * m_len)
                            shard_buf["log_probs"].extend(r_item["traj_log_probs"])
                        shard_buf["games_in_shard"] += 1
                    flush_shard(force=False)

                del pair_records[slot.seed_idx]

        while next_task_ptr < total_tasks or active:
            while len(active) < self.parallel_envs and next_task_ptr < total_tasks:
                s_idx, sp_idx, c_seat, deck = task_queue[next_task_ptr]
                next_task_ptr += 1
                active.append(_ActiveSlot(s_idx, sp_idx, c_seat, deck))

            chal_slots: List[_ActiveSlot] = []
            chal_obs: List[np.ndarray] = []
            chal_masks: List[np.ndarray] = []

            cham_slots: List[_ActiveSlot] = []
            cham_obs: List[np.ndarray] = []
            cham_masks: List[np.ndarray] = []

            for slot in active:
                pid = slot.game.get_player_id()
                obs, mask = encode_from_game(slot.game, pid)
                if pid == slot.challenger_seat:
                    chal_slots.append(slot)
                    chal_obs.append(obs)
                    chal_masks.append(mask)
                else:
                    cham_slots.append(slot)
                    cham_obs.append(obs)
                    cham_masks.append(mask)

            if chal_slots:
                chal_acts, chal_logps = challenger.react_batch(chal_obs, chal_masks)
                for slot, obs, act, mask, logp in zip(chal_slots, chal_obs, chal_acts, chal_masks, chal_logps):
                    if self.record_challenger_trajectories and int(mask.sum()) > 1:
                        slot.traj_obs.append(obs)
                        slot.traj_actions.append(int(act))
                        slot.traj_masks.append(mask)
                        slot.traj_log_probs.append(float(logp))
                    slot.game.step(int(act))
                    slot.turns += 1

            if cham_slots:
                cham_acts, _ = champion.react_batch(cham_obs, cham_masks)
                for slot, act in zip(cham_slots, cham_acts):
                    slot.game.step(int(act))
                    slot.turns += 1

            still_active: List[_ActiveSlot] = []
            for slot in active:
                if slot.game.is_over():
                    finalize_slot(slot)
                else:
                    still_active.append(slot)
            active = still_active

        flush_shard(force=True)

        n_games = max(1, len(chal_scores))
        n_pairs = max(1, len(pair_means))
        pair_arr = np.asarray(pair_means, dtype=np.float64)
        pair_avg = float(pair_arr.mean()) if pair_arr.size > 0 else 0.0
        pair_std = float(pair_arr.std(ddof=1)) if pair_arr.size > 1 else 0.0
        pair_se = pair_std / math.sqrt(n_pairs) if n_pairs > 1 else 0.0

        stat = LaiziStat(
            games=len(chal_scores),
            pairs=len(pair_means),
            avg_score=float(np.mean(chal_scores)) if chal_scores else 0.0,
            pair_avg_score=pair_avg,
            pair_se=pair_se,
            ci95=1.96 * pair_se,
            win_rate=wins / n_games,
            draw_rate=draws / n_games,
            loss_rate=losses / n_games,
            pair_win_rate=float((pair_arr > 0).mean()) if pair_arr.size > 0 else 0.0,
            zimo_rate=zimos / n_games,
            ron_rate=rons / n_games,
            rob_kong_rate=rob_kongs / n_games,
            dianpao_rate=dianpaos / n_games,
            furo_rate=furos / n_games,
            avg_win_fan=(win_fan_sum / win_fan_cnt) if win_fan_cnt > 0 else 0.0,
            avg_turns=total_turns / n_games,
        )
        return stat, saved_files
