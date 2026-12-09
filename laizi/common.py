# coding=utf-8
"""Shared utilities, parameter counting, optimizer groups, and TCP IPC helpers."""
from functools import partial
from io import BytesIO
import logging
import os
import shutil
import socket
import struct
import tempfile
import time
from typing import Tuple

import torch
from torch import nn
from tqdm.auto import tqdm as orig_tqdm

tqdm = partial(orig_tqdm, unit="batch", dynamic_ncols=True, ascii=True)


def parameter_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def resolve_device(req_device=None, default: str = "cpu") -> torch.device:
    """Resolve a requested torch device, falling back to CPU when CUDA is unavailable."""
    raw = default if req_device is None or req_device == "" else req_device
    dev = raw if isinstance(raw, torch.device) else torch.device(str(raw).strip().lower())
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            logging.warning(f"CUDA device {dev} requested but unavailable; falling back to CPU")
            return torch.device("cpu")
        if dev.index is not None and dev.index >= torch.cuda.device_count():
            logging.warning(
                f"CUDA device {dev} out of range (device_count={torch.cuda.device_count()}); "
                "falling back to CPU"
            )
            return torch.device("cpu")
    return dev


def atomic_torch_save(obj, path: str) -> None:
    """Atomically write a PyTorch file via temp file + os.replace in the target directory."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".pth", dir=parent or ".")
    os.close(fd)
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, abs_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def atomic_copy_file(src: str, dst: str) -> None:
    """Atomically copy `src` to `dst` via temp file + os.replace in the destination directory."""
    abs_dst = os.path.abspath(dst)
    parent = os.path.dirname(abs_dst)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".pth", dir=parent or ".")
    os.close(fd)
    try:
        shutil.copyfile(src, tmp_path)
        os.replace(tmp_path, abs_dst)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def build_optimizer_param_groups(models, weight_decay: float):
    decay_params = []
    no_decay_params = []
    for model in models:
        params_dict = {}
        to_decay = set()
        for mod_name, mod in model.named_modules():
            for name, param in mod.named_parameters(prefix=mod_name, recurse=False):
                if not param.requires_grad:
                    continue
                params_dict[name] = param
                if isinstance(mod, (nn.Linear, nn.Conv1d)) and name.endswith("weight"):
                    to_decay.add(name)
        decay_params.extend(params_dict[name] for name in sorted(to_decay))
        no_decay_params.extend(params_dict[name] for name in sorted(params_dict.keys() - to_decay))
    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


class UnexpectedEOF(Exception):
    def __init__(self):
        super().__init__("unexpected EOF")


def recv_binary(conn: socket.socket, size: int) -> bytes:
    assert size > 0
    ret = bytearray(size)
    buf = memoryview(ret)
    while len(buf) > 0:
        n = conn.recv_into(buf)
        if n == 0:
            raise UnexpectedEOF()
        buf = buf[n:]
    return bytes(ret)


def send_msg(conn: socket.socket, msg, packed: bool = False) -> None:
    if packed:
        tx = msg
    else:
        buf = BytesIO()
        torch.save(msg, buf)
        tx = buf.getbuffer()
    conn.sendall(struct.pack("<Q", len(tx)))
    conn.sendall(tx)


def recv_msg(conn: socket.socket, map_location=torch.device("cpu")):
    rx = recv_binary(conn, 8)
    (size,) = struct.unpack("<Q", rx)
    rx = recv_binary(conn, size)
    return torch.load(BytesIO(rx), weights_only=False, map_location=map_location)


def drain_remote(remote: Tuple[str, int], poll_interval: float = 2.0) -> str:
    while True:
        with socket.socket() as conn:
            conn.connect(remote)
            send_msg(conn, {"type": "drain"})
            msg = recv_msg(conn)
        if msg["count"] == 0:
            time.sleep(poll_interval)
            continue
        return msg["drain_dir"]


def submit_param_remote(
    remote: Tuple[str, int],
    brain: nn.Module,
    policy_net: nn.Module,
    value_net: nn.Module = None,
    *,
    is_idle: bool = False,
) -> None:
    payload = {
        "type": "submit_param",
        "mortal": {k: v.detach().cpu() for k, v in brain.state_dict().items()},
        "policy_net": {k: v.detach().cpu() for k, v in policy_net.state_dict().items()},
        "is_idle": is_idle,
    }
    if value_net is not None:
        payload["value_net"] = {k: v.detach().cpu() for k, v in value_net.state_dict().items()}
    with socket.socket() as conn:
        conn.connect(remote)
        send_msg(conn, payload)
        _ = recv_msg(conn)
