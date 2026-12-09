# coding=utf-8
"""TestPlayer and TrainPlayer wrappers for Two-Player Laizi Mahjong."""
import logging
import os
import secrets
import shutil
from typing import Optional
import uuid

import torch

from laizi.arena import LaiziStat, OneVsOne
from laizi.engine import LaiziMortalEngine, load_engine_from_spec


class TestPlayer:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.baseline_spec = cfg["baseline"]["test"]
        self.baseline_engine = load_engine_from_spec(self.baseline_spec, default_name="test_baseline")
        self.chal_version = cfg["control"].get("version", 4)
        self.enable_amp = cfg["control"].get("enable_amp", False)
        self.test_cfg = cfg["test_play"]
        self.parallel_envs = self.test_cfg.get("parallel_envs", 64)
        self.log_dir = os.path.abspath(self.test_cfg["log_dir"])

    def reload_baseline_if_needed(self) -> None:
        if self.baseline_spec.get("type") == "checkpoint" and os.path.exists(
            self.baseline_spec.get("state_file", "")
        ):
            self.baseline_engine = load_engine_from_spec(
                self.baseline_spec, default_name="test_baseline"
            )

    def test_play(self, total_games: int, brain, policy_net, device: torch.device) -> LaiziStat:
        seed_count = max(1, int(total_games) // 2)
        engine_chal = LaiziMortalEngine(
            brain,
            policy_net,
            version=self.chal_version,
            device=device,
            enable_amp=self.enable_amp,
            explore_rate=0.0,
            name="mortal_laizi",
        )
        arena = OneVsOne(
            parallel_envs=self.parallel_envs,
            log_dir=None,
            record_challenger_trajectories=False,
        )
        stat, _ = arena.py_vs_py(
            challenger=engine_chal,
            champion=self.baseline_engine,
            seed_start=200_000,
            seed_count=seed_count,
        )
        return stat


class TrainPlayer:
    def __init__(
        self,
        cfg: dict,
        *,
        worker_id: Optional[str] = None,
        randomize_seed: bool = False,
    ):
        self.cfg = cfg
        self.baseline_spec = cfg["baseline"]["train"]
        self.baseline_engine = load_engine_from_spec(self.baseline_spec, default_name="train_baseline")
        self._loaded_mtime = self._checkpoint_mtime()

        profile = os.environ.get("TRAIN_PLAY_PROFILE", "default")
        logging.info(f"using train_play profile: {profile}")
        tp_cfg = cfg["train_play"][profile]
        self.chal_version = cfg["control"].get("version", 4)
        self.enable_amp = cfg["control"].get("enable_amp", False)
        self.base_log_dir = os.path.abspath(tp_cfg["log_dir"])
        self.worker_id = worker_id or f"pid{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self.log_dir = os.path.join(self.base_log_dir, self.worker_id)
        self.explore_rate = float(tp_cfg.get("explore_rate", 1.0))
        if self.explore_rate <= 0.0:
            logging.warning(
                "TrainPlayer explore_rate=%.3f <= 0 uses deterministic greedy actions, "
                "which lacks support on non-greedy actions for PPO importance sampling.",
                self.explore_rate,
            )
        self.seed_count = max(1, int(tp_cfg["games"]) // 2)
        self.parallel_envs = int(tp_cfg.get("parallel_envs", 64))
        self.repeats = max(1, int(tp_cfg.get("repeats", 1)))
        base_seed = int(tp_cfg.get("seed_start", 10_000))
        if randomize_seed:
            self.train_seed = base_seed + secrets.randbelow(2**30)
        else:
            self.train_seed = base_seed
        self.repeat_counter = 0

    def cleanup(self) -> None:
        if os.path.isdir(self.log_dir):
            shutil.rmtree(self.log_dir, ignore_errors=True)

    def _checkpoint_mtime(self) -> float:
        if self.baseline_spec.get("type") != "checkpoint":
            return 0.0
        sf = self.baseline_spec.get("state_file", "")
        return os.path.getmtime(sf) if sf and os.path.exists(sf) else 0.0

    def maybe_refresh_baseline(self) -> None:
        mtime = self._checkpoint_mtime()
        if mtime > self._loaded_mtime:
            self.baseline_engine = load_engine_from_spec(
                self.baseline_spec, default_name="train_baseline"
            )
            self._loaded_mtime = mtime
            logging.info("reloaded updated baseline checkpoint for self-play")

    def train_play(self, brain, policy_net, device: torch.device):
        self.maybe_refresh_baseline()
        engine_chal = LaiziMortalEngine(
            brain,
            policy_net,
            version=self.chal_version,
            device=device,
            enable_amp=self.enable_amp,
            explore_rate=self.explore_rate,
            name="trainee",
        )
        if os.path.isdir(self.log_dir):
            shutil.rmtree(self.log_dir)
        os.makedirs(self.log_dir, exist_ok=True)

        arena = OneVsOne(
            parallel_envs=self.parallel_envs,
            log_dir=self.log_dir,
            record_challenger_trajectories=True,
        )
        stat, file_list = arena.py_vs_py(
            challenger=engine_chal,
            champion=self.baseline_engine,
            seed_start=self.train_seed,
            seed_count=self.seed_count,
        )

        self.repeat_counter += 1
        if self.repeat_counter >= self.repeats:
            self.train_seed += self.seed_count
            self.repeat_counter = 0

        return stat, file_list
