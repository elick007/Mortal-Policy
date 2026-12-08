# coding=utf-8
"""TOML configuration loader with zero-dependency fallback for Python 3.10+."""
import os


def load_toml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    for mod_name in ("tomllib", "tomli", "pip._vendor.tomli", "toml"):
        try:
            mod = __import__(mod_name, fromlist=["loads"])
            return mod.loads(content)
        except ImportError:
            continue
    raise RuntimeError("No TOML parser available in current Python environment")


def get_config_path() -> str:
    default_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.toml")
    fallback_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example.toml")
    env_path = os.environ.get("LAIZI_CFG")
    if env_path:
        return env_path
    if os.path.exists(default_path):
        return default_path
    return fallback_path


config = load_toml(get_config_path())
