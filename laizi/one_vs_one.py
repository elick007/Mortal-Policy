# coding=utf-8
"""Head-to-head Duplicate-Deal 1v1 Evaluation (`one_vs_one.py`, analogous to `mortal/one_vs_three.py`)."""
import logging
import os
import sys
from typing import Optional

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np

import laizi.prelude  # noqa: F401
from laizi.arena import OneVsOne
from laizi.config import get_config_path, load_toml
from laizi.engine import load_engine_from_spec


def run_benchmark(cfg: Optional[dict] = None) -> dict:
    if cfg is None:
        cfg = load_toml(get_config_path())

    bench_cfg = cfg["1v1"]
    games_per_iter = int(bench_cfg["games_per_iter"])
    seeds_per_iter = max(1, games_per_iter // 2)
    iters = max(1, int(bench_cfg["iters"]))
    parallel_envs = int(bench_cfg.get("parallel_envs", 64))
    seed_start = int(bench_cfg.get("seed_start", 10_000))

    engine_chal = load_engine_from_spec(bench_cfg["challenger"], default_name="challenger")
    engine_cham = load_engine_from_spec(bench_cfg["champion"], default_name="champion")
    logging.info(f"1v1 Duplicate Benchmark: {engine_chal.name} vs {engine_cham.name}")

    iter_scores = []
    total_games = 0
    last_stat = None

    for i in range(iters):
        cur_seed = seed_start + i * seeds_per_iter
        arena = OneVsOne(
            parallel_envs=parallel_envs,
            log_dir=None,
            record_challenger_trajectories=False,
        )
        stat, _ = arena.py_vs_py(
            challenger=engine_chal,
            champion=engine_cham,
            seed_start=cur_seed,
            seed_count=seeds_per_iter,
        )
        last_stat = stat
        total_games += stat.games
        iter_scores.append(stat.avg_score)
        cumulative_mean = float(np.mean(iter_scores))
        print("-" * 72)
        print(f"[Iter {i + 1}/{iters}] {stat.summary_str()}")
        print(f"Cumulative ({total_games} games): net={cumulative_mean:+.3f} pt/g")

    return {
        "total_games": total_games,
        "cumulative_avg_score": float(np.mean(iter_scores)),
        "last_stat": last_stat,
    }


def main():
    run_benchmark()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
