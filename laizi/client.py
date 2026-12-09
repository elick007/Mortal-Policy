# coding=utf-8
"""Self-Play Actor Client for distributed online training with `laizi/server.py`."""
import gc
import logging
import os
import socket
import sys
import time
from typing import Optional

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import torch

import laizi.prelude  # noqa: F401
from laizi.common import recv_msg, resolve_device, send_msg
from laizi.config import get_config_path, load_toml
from laizi.model import build_models
from laizi.player import TrainPlayer


def run_client(
    cfg: Optional[dict] = None,
    max_iters: int = 0,
    worker_id: Optional[str] = None,
) -> None:
    if cfg is None:
        cfg = load_toml(get_config_path())

    remote = (cfg["online"]["remote"]["host"], int(cfg["online"]["remote"]["port"]))
    device = resolve_device(cfg["control"].get("device", "cuda:0"), default="cuda:0")

    brain, policy_net, _ = build_models(cfg, device)
    brain.eval()
    policy_net.eval()
    if cfg["online"].get("enable_compile", False):
        brain.compile()
        policy_net.compile()

    train_player = TrainPlayer(cfg, worker_id=worker_id, randomize_seed=True)
    param_version = -1
    history_window = int(cfg["online"].get("history_window", 20))
    score_history = []
    iters = 0

    try:
        while True:
            while True:
                with socket.socket() as conn:
                    conn.connect(remote)
                    send_msg(conn, {"type": "get_param", "param_version": param_version})
                    rsp = recv_msg(conn, map_location=device)
                    if rsp["status"] == "ok":
                        param_version = int(rsp["param_version"])
                        break
                time.sleep(1.5)

            brain.load_state_dict(rsp["mortal"])
            policy_net.load_state_dict(rsp["policy_net"])
            logging.info(f"updated parameters to version {param_version}")

            stat, file_list = train_player.train_play(brain, policy_net, device)
            score_history.append(stat.avg_score)
            if len(score_history) > history_window:
                score_history.pop(0)
            ma_score = float(np.mean(score_history))
            logging.info(f"rollout: {stat.summary_str()} | MA({len(score_history)})={ma_score:+.3f} pt/g")

            logs = {}
            for fp in file_list:
                with open(fp, "rb") as f:
                    logs[os.path.basename(fp)] = f.read()

            with socket.socket() as conn:
                conn.connect(remote)
                send_msg(
                    conn,
                    {
                        "type": "submit_replay",
                        "logs": logs,
                        "param_version": param_version,
                    },
                )
                _ = recv_msg(conn)

            iters += 1
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if max_iters > 0 and iters >= max_iters:
                break
    finally:
        train_player.cleanup()


def main():
    run_client()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
