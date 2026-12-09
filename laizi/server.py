# coding=utf-8
"""Distributed TCP Replay & Parameter Server for Two-Player Laizi Mahjong."""
from collections import OrderedDict
from dataclasses import dataclass
from io import BytesIO
import logging
import os
import shutil
from socketserver import BaseRequestHandler, ThreadingTCPServer
import sys
from threading import Lock
from typing import Optional

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch

import laizi.prelude  # noqa: F401
from laizi.common import UnexpectedEOF, recv_msg, send_msg
from laizi.config import get_config_path, load_toml


@dataclass
class ServerState:
    buffer_dir: str
    drain_dir: str
    capacity: int
    min_drain_shards: int
    force_sequential: bool
    dir_lock: Lock
    param_lock: Lock
    buffer_size: int = 0
    submission_id: int = 0
    mortal_param: Optional[OrderedDict] = None
    policy_param: Optional[OrderedDict] = None
    param_version: int = 0
    idle_param_version: int = 0
    trainer_busy: bool = False


class ReplayHandler(BaseRequestHandler):
    def handle(self):
        S: ServerState = self.server.app_state  # type: ignore
        msg = recv_msg(self.request)
        match msg["type"]:
            case "get_param":
                mortal_param = None
                policy_param = None
                param_version = 0
                status = "ok"
                with S.dir_lock:
                    limit = S.min_drain_shards if S.force_sequential else S.capacity
                    overflow = S.buffer_size >= limit
                    with S.param_lock:
                        has_param = S.mortal_param is not None and S.policy_param is not None
                        busy = S.force_sequential and S.trainer_busy
                        if overflow:
                            status = "samples overflow"
                        elif not has_param:
                            status = "empty param"
                        elif busy:
                            status = "trainer is busy"
                        else:
                            mortal_param = S.mortal_param
                            policy_param = S.policy_param
                            param_version = S.param_version

                if status != "ok":
                    send_msg(self.request, {"status": status})
                    return

                buf = BytesIO()
                res = {
                    "status": "ok",
                    "mortal": mortal_param,
                    "policy_net": policy_param,
                    "param_version": param_version,
                }
                torch.save(res, buf)
                send_msg(self.request, buf.getbuffer(), packed=True)

            case "submit_replay":
                with S.dir_lock:
                    for filename, content in msg["logs"].items():
                        filepath = os.path.join(S.buffer_dir, f"{S.submission_id}_{filename}")
                        with open(filepath, "wb") as f:
                            f.write(content)
                    S.buffer_size += len(msg["logs"])
                    S.submission_id += 1
                    logging.info(f"replay buffer shards: {S.buffer_size}")
                send_msg(self.request, {"status": "ok"})

            case "submit_param":
                with S.param_lock:
                    S.mortal_param = msg["mortal"]
                    S.policy_param = msg.get("policy_net") or msg.get("dqn")
                    S.param_version += 1
                    if msg.get("is_idle", False):
                        S.idle_param_version = S.param_version
                        S.trainer_busy = False
                send_msg(self.request, {"status": "ok", "param_version": S.param_version})

            case "drain":
                drained_size = 0
                with S.dir_lock:
                    buf_list = os.listdir(S.buffer_dir)
                    raw_count = len(buf_list)
                    S.buffer_size = raw_count
                    drain_ready = (
                        raw_count >= S.min_drain_shards if S.force_sequential else raw_count > 0
                    )
                    if drain_ready and raw_count > 0:
                        for old_fn in os.listdir(S.drain_dir):
                            os.remove(os.path.join(S.drain_dir, old_fn))
                        for fn in buf_list:
                            shutil.move(
                                os.path.join(S.buffer_dir, fn),
                                os.path.join(S.drain_dir, fn),
                            )
                        drained_size = raw_count
                        S.buffer_size = 0
                        with S.param_lock:
                            S.trainer_busy = True
                        logging.info(f"drained {drained_size} shards to trainer")
                send_msg(self.request, {"count": drained_size, "drain_dir": S.drain_dir})


class ReplayTCPServer(ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, app_state: ServerState):
        self.app_state = app_state
        super().__init__(server_address, ReplayHandler, bind_and_activate=True)

    def handle_error(self, request, client_address):
        typ, _, _ = sys.exc_info()
        if typ is BrokenPipeError or typ is UnexpectedEOF:
            return
        return super().handle_error(request, client_address)


def create_server(cfg: Optional[dict] = None) -> ReplayTCPServer:
    if cfg is None:
        cfg = load_toml(get_config_path())
    srv_cfg = cfg["online"]["server"]
    buf_dir = os.path.abspath(srv_cfg["buffer_dir"])
    drn_dir = os.path.abspath(srv_cfg["drain_dir"])
    for d in (buf_dir, drn_dir):
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    capacity = max(1, int(srv_cfg["capacity"]))
    min_drain_shards = max(
        1, min(int(srv_cfg.get("min_drain_shards", capacity)), capacity)
    )
    app_state = ServerState(
        buffer_dir=buf_dir,
        drain_dir=drn_dir,
        capacity=capacity,
        min_drain_shards=min_drain_shards,
        force_sequential=bool(srv_cfg.get("force_sequential", False)),
        dir_lock=Lock(),
        param_lock=Lock(),
    )
    bind_addr = (cfg["online"]["remote"]["host"], int(cfg["online"]["remote"]["port"]))
    return ReplayTCPServer(bind_addr, app_state)


def main():
    cfg = load_toml(get_config_path())
    with create_server(cfg) as server:
        host, port = server.server_address
        logging.info(f"laizi replay server listening on {host}:{port}")
        server.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
