# coding=utf-8
"""Online Phase 2 training (Dual-Clip PPO + Importance Sampling + Duplicate Self-Play)."""
from copy import deepcopy
from datetime import datetime
import gc
from itertools import chain
import logging
import os
import shutil
import sys
from typing import Optional

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
from torch import optim
from torch.amp import GradScaler
from torch.distributions import Categorical
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import laizi.prelude  # noqa: F401
from laizi.common import (
    atomic_copy_file,
    atomic_torch_save,
    build_optimizer_param_groups,
    drain_remote,
    parameter_count,
    resolve_device,
    submit_param_remote,
    tqdm,
)
from laizi.config import get_config_path, load_toml
from laizi.consts import obs_shape
from laizi.dataset import LaiziFileDatasetsIter, worker_init_fn
from laizi.lr_scheduler import LinearWarmUpCosineAnnealingLR
from laizi.model import build_models
from laizi.player import TestPlayer, TrainPlayer
from laizi.reward_calculator import (
    RewardStandardizer,
    create_shared_stats,
    export_shared_stats_dict,
    load_shared_stats_dict,
    reset_shared_stats,
)


def train(cfg: Optional[dict] = None) -> dict:
    if cfg is None:
        cfg = load_toml(get_config_path())

    ctrl = cfg["control"]
    online_cfg = cfg["online"]
    in_process = bool(online_cfg.get("in_process", True))
    max_epochs = int(online_cfg.get("max_epochs", 0) or 0)
    max_train_steps = int(ctrl.get("max_steps", 0) or 0)

    version = ctrl.get("version", 4)
    batch_size = int(ctrl["batch_size"])
    opt_step_every = int(ctrl.get("opt_step_every", 1))
    save_every = int(ctrl["save_every"])
    test_every = int(ctrl["test_every"])
    submit_every = int(ctrl.get("submit_every", save_every))
    test_games = int(cfg["test_play"]["games"])

    assert save_every % opt_step_every == 0
    assert test_every % save_every == 0

    device = resolve_device(ctrl.get("device", "cuda:0"), default="cuda:0")
    torch.backends.cudnn.benchmark = bool(ctrl.get("enable_cudnn_benchmark", False))
    enable_amp = bool(ctrl.get("enable_amp", False)) and device.type == "cuda"
    enable_compile = bool(ctrl.get("enable_compile", False))

    ds_cfg = cfg["dataset"]
    optim_cfg = cfg["optim"]
    pol_cfg = cfg["policy"]

    adv_mode = pol_cfg.get("online_advantage_mode", "value")
    entropy_weight = float(pol_cfg.get("entropy_weight", 1e-3))
    clip_ratio = float(pol_cfg.get("clip_ratio", 0.2))
    dual_clip = float(pol_cfg.get("dual_clip", 3.0))
    value_coef = float(pol_cfg.get("value_coef", 0.5))
    detach_value_backbone = bool(pol_cfg.get("detach_value_backbone", False))

    brain, policy_net, value_net = build_models(cfg, device)
    all_models = (brain, policy_net, value_net)
    if enable_compile:
        for m in all_models:
            m.compile()

    logging.info(f"version: {version} | in_process={in_process} | adv_mode={adv_mode}")
    logging.info(f"obs shape: {obs_shape(version)}")
    logging.info(f"brain params: {parameter_count(brain):,}")
    logging.info(f"policy params: {parameter_count(policy_net):,}")

    param_groups = build_optimizer_param_groups(all_models, float(optim_cfg["weight_decay"]))
    optimizer = optim.AdamW(
        param_groups,
        lr=1.0,
        weight_decay=0.0,
        betas=tuple(optim_cfg["betas"]),
        eps=float(optim_cfg["eps"]),
    )
    scheduler = LinearWarmUpCosineAnnealingLR(optimizer, **optim_cfg["scheduler"])
    scaler = GradScaler(device.type, enabled=enable_amp)

    state_file = ctrl["state_file"]
    best_state_file = ctrl["best_state_file"]
    for fp in (state_file, best_state_file):
        parent = os.path.dirname(os.path.abspath(fp))
        if parent:
            os.makedirs(parent, exist_ok=True)
    os.makedirs(os.path.abspath(ctrl["tensorboard_dir"]), exist_ok=True)

    shared_stats = create_shared_stats()
    standardizer = RewardStandardizer(shared_stats)
    best_perf = {"avg_score": -1e9, "pair_win_rate": 0.0}
    steps = 0
    loaded_online_progress = None

    if os.path.exists(state_file):
        state = torch.load(state_file, weights_only=False, map_location=device)
        ts = datetime.fromtimestamp(state["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
        logging.info(f"loaded checkpoint from {state_file} ({ts})")
        brain.load_state_dict(state["mortal"])
        policy_net.load_state_dict(state["policy_net"])
        if "value_net" in state:
            value_net.load_state_dict(state["value_net"])
        if state.get("config", {}).get("control", {}).get("online", False):
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            load_shared_stats_dict(shared_stats, state.get("shared_stats"))
            loaded_online_progress = state.get("online_progress")
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        best_perf = state.get("best_perf", best_perf)
        if state.get("config", {}).get("control", {}).get("online", False):
            steps = int(state.get("steps", 0))

    if max_train_steps > 0 and steps >= max_train_steps:
        logging.info(
            f"checkpoint already at step {steps:,} >= max_steps ({max_train_steps:,}); skipping online training"
        )
        return {"steps": steps, "epochs": 0, "state_file": state_file}

    remote = (online_cfg["remote"]["host"], int(online_cfg["remote"]["port"]))
    if not in_process:
        submit_param_remote(remote, brain, policy_net, value_net, is_idle=True)
        logging.info("submitted initial parameters to replay server")

    train_player = TrainPlayer(cfg) if in_process else None
    rollout_epoch = 0
    if isinstance(loaded_online_progress, dict):
        rollout_epoch = max(0, int(loaded_online_progress.get("rollout_epoch", 0)))
        if train_player is not None:
            if "train_seed" in loaded_online_progress:
                train_player.train_seed = int(loaded_online_progress["train_seed"])
            if "repeat_counter" in loaded_online_progress:
                train_player.repeat_counter = int(loaded_online_progress["repeat_counter"])
    test_player = TestPlayer(cfg)
    writer = SummaryWriter(ctrl["tensorboard_dir"])
    optimizer.zero_grad(set_to_none=True)

    stats = {
        "important_ratio": 0.0,
        "entropy": 0.0,
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "loss": 0.0,
    }
    stats_batches = 0
    accum_steps = 0
    max_grad_norm = float(optim_cfg.get("max_grad_norm", 0.0))

    saved_at_current_step = True

    def flush_optimizer(scale_factor: float = 1.0) -> None:
        nonlocal accum_steps
        if accum_steps == 0:
            return
        if scale_factor != 1.0 or max_grad_norm > 0:
            scaler.unscale_(optimizer)
        if scale_factor != 1.0:
            for g in optimizer.param_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        p.grad.mul_(scale_factor)
        if max_grad_norm > 0:
            params = chain.from_iterable(g["params"] for g in optimizer.param_groups)
            clip_grad_norm_(params, max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        accum_steps = 0

    def save_checkpoint() -> dict:
        nonlocal saved_at_current_step
        if accum_steps > 0:
            flush_optimizer(float(opt_step_every) / float(accum_steps))
        cfg_copy = deepcopy(cfg)
        cfg_copy["control"]["online"] = True
        stats_dict = export_shared_stats_dict(shared_stats, writer=writer, steps=steps)
        online_progress = {"rollout_epoch": rollout_epoch}
        if train_player is not None:
            online_progress["train_seed"] = int(train_player.train_seed)
            online_progress["repeat_counter"] = int(train_player.repeat_counter)
        ckpt = {
            "mortal": brain.state_dict(),
            "policy_net": policy_net.state_dict(),
            "value_net": value_net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "steps": steps,
            "timestamp": datetime.now().timestamp(),
            "best_perf": best_perf,
            "config": cfg_copy,
            "shared_stats": stats_dict,
            "online_progress": online_progress,
        }
        atomic_torch_save(ckpt, state_file)
        if not os.path.exists(best_state_file):
            atomic_copy_file(state_file, best_state_file)
        saved_at_current_step = True
        return ckpt

    epoch_idx = 0
    try:
        while True:
            if max_train_steps > 0 and steps >= max_train_steps:
                break
            epoch_idx += 1
            rollout_epoch += 1
            reset_shared_stats(shared_stats)
            if in_process:
                sp_stat, file_list = train_player.train_play(brain, policy_net, device)
                brain.train()
                policy_net.train()
                value_net.train()
                logging.info(f"[SELF-PLAY epoch {epoch_idx}] {sp_stat.summary_str()}")
                writer.add_scalar("self_play/avg_score", sp_stat.avg_score, steps)
                writer.add_scalar("self_play/pair_win_rate", sp_stat.pair_win_rate, steps)
            else:
                dirname = drain_remote(remote)
                file_list = sorted(os.path.join(dirname, p) for p in os.listdir(dirname))
                logging.info(f"[DRAIN epoch {epoch_idx}] drained {len(file_list)} rollout shards")

            if not file_list:
                continue

            file_data = LaiziFileDatasetsIter(
                file_list,
                skip_single_action=ds_cfg.get("skip_single_action", True),
                file_batch_size=max(1, len(file_list)),
                reserve_ratio=0.0,
                shuffle_buffer_size=ds_cfg.get("shuffle_buffer_size", 4096),
                num_epochs=ds_cfg.get("num_epochs", 1),
                enable_augmentation=ds_cfg.get("enable_augmentation", False),
                augmented_first=ds_cfg.get("augmented_first", False),
                shuffle=True,
                seed=ds_cfg.get("seed", 42) + rollout_epoch,
            )
            num_workers = int(ds_cfg.get("num_workers", 0))
            loader_kwargs = dict(
                dataset=file_data,
                batch_size=batch_size,
                drop_last=False,
                num_workers=num_workers,
                pin_memory=(device.type == "cuda"),
            )
            if num_workers > 0:
                loader_kwargs["worker_init_fn"] = worker_init_fn

            data_loader = DataLoader(**loader_kwargs)
            pb = tqdm(total=save_every, desc=f"ONLINE-PPO-E{epoch_idx}", initial=steps % save_every)

            for batch in data_loader:
                if max_train_steps > 0 and steps >= max_train_steps:
                    break
                obs, actions, masks, returns, dup_diffs, behavior_log_probs = batch
                if obs.shape[0] < 2:
                    continue
                obs = obs.to(dtype=torch.float32, device=device, non_blocking=True)
                actions = actions.to(dtype=torch.int64, device=device, non_blocking=True)
                masks = masks.to(dtype=torch.bool, device=device, non_blocking=True)
                returns = returns.to(dtype=torch.float32, device=device, non_blocking=True)
                dup_diffs = dup_diffs.to(dtype=torch.float32, device=device, non_blocking=True)
                old_log_prob = behavior_log_probs.to(dtype=torch.float32, device=device, non_blocking=True)
                assert masks[torch.arange(obs.shape[0], device=device), actions].all()
                assert torch.isfinite(old_log_prob).all() and (old_log_prob <= 1e-5).all()

                with torch.autocast(device.type, enabled=enable_amp):
                    phi = brain(obs)
                    logits = policy_net.forward_logits(phi, masks)
                    v_in = phi.detach() if detach_value_backbone else phi
                    v_pred = value_net(v_in)

                    if adv_mode == "duplicate_value":
                        # Fit ValueHead to E[dup_diffs | s] so dup_diffs - V(s) is zero-mean without
                        # double-subtracting initial-deal value.
                        value_target = dup_diffs
                        raw_adv = dup_diffs - v_pred.detach().float()
                    elif adv_mode == "value":
                        value_target = returns
                        raw_adv = returns - v_pred.detach().float()
                    elif adv_mode == "return":
                        value_target = returns
                        raw_adv = dup_diffs
                    else:
                        raise ValueError(f"Unsupported online_advantage_mode: {adv_mode!r}")

                    # Track per-epoch raw_adv statistics for telemetry while using per-batch
                    # standardization for PPO so baseline refreshes cannot poison the advantage mean.
                    standardizer.update_and_standardize_tensor(raw_adv)
                    adv_mean = raw_adv.mean()
                    adv_std = raw_adv.std(unbiased=False).clamp_min(1e-6)
                    advantage = (raw_adv - adv_mean) / adv_std

                    dist = Categorical(logits=logits.float())
                    new_log_prob = dist.log_prob(actions)
                    ratio = torch.clamp(new_log_prob - old_log_prob, -20.0, 20.0).exp()

                    loss1 = ratio * advantage
                    loss2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * advantage
                    min_loss = torch.min(loss1, loss2)
                    clip_loss = torch.where(
                        advantage < 0,
                        torch.max(min_loss, dual_clip * advantage),
                        min_loss,
                    )
                    entropy = dist.entropy()
                    policy_loss = -(clip_loss + entropy_weight * entropy).mean()
                    value_loss = F.smooth_l1_loss(v_pred.float(), value_target)
                    loss = policy_loss + value_coef * value_loss

                scaler.scale(loss / opt_step_every).backward()

                with torch.inference_mode():
                    stats["important_ratio"] += float(ratio.mean().item())
                    stats["entropy"] += float(entropy.mean().item())
                    stats["policy_loss"] += float(policy_loss.item())
                    stats["value_loss"] += float(value_loss.item())
                    stats["loss"] += float(loss.item())

                steps += 1
                saved_at_current_step = False
                accum_steps += 1
                stats_batches += 1
                if accum_steps >= opt_step_every:
                    flush_optimizer(1.0)
                pb.update(1)

                if not in_process and steps % submit_every == 0:
                    if accum_steps > 0:
                        flush_optimizer(float(opt_step_every) / float(accum_steps))
                    submit_param_remote(remote, brain, policy_net, value_net, is_idle=False)

                if steps % save_every == 0:
                    pb.close()
                    denom = max(1, stats_batches)
                    for k in stats:
                        writer.add_scalar(f"online/{k}", stats[k] / denom, steps)
                        stats[k] = 0.0
                    stats_batches = 0
                    writer.add_scalar("online/lr", optimizer.param_groups[0]["lr"], steps)
                    writer.flush()

                    save_checkpoint()
                    logging.info(f"saved online checkpoint at step {steps:,} -> {state_file}")

                    if steps % test_every == 0:
                        t_stat = test_player.test_play(test_games, brain, policy_net, device)
                        brain.train()
                        policy_net.train()
                        value_net.train()
                        logging.info(f"[TEST step {steps:,}] {t_stat.summary_str()}")
                        writer.add_scalar("test_play/avg_score", t_stat.avg_score, steps)
                        writer.add_scalar("test_play/pair_win_rate", t_stat.pair_win_rate, steps)
                        writer.flush()

                        if t_stat.avg_score >= best_perf["avg_score"]:
                            past = best_perf["avg_score"]
                            best_perf["avg_score"] = t_stat.avg_score
                            best_perf["pair_win_rate"] = t_stat.pair_win_rate
                            save_checkpoint()
                            atomic_copy_file(state_file, best_state_file)
                            logging.info(
                                f"new best online record: {past:+.3f} -> {t_stat.avg_score:+.3f} pt/g, "
                                f"saved to {best_state_file}"
                            )

                    if max_train_steps > 0 and steps >= max_train_steps:
                        break
                    pb = tqdm(total=save_every, desc=f"ONLINE-PPO-E{epoch_idx}")

                if max_train_steps > 0 and steps >= max_train_steps:
                    pb.close()
                    if not saved_at_current_step:
                        save_checkpoint()
                    break

            pb.close()
            if accum_steps > 0:
                flush_optimizer(float(opt_step_every) / float(accum_steps))
            if not in_process:
                submit_param_remote(remote, brain, policy_net, value_net, is_idle=True)

            gc.collect()
            if (max_epochs > 0 and epoch_idx >= max_epochs) or (
                max_train_steps > 0 and steps >= max_train_steps
            ):
                if steps > 0 and not saved_at_current_step:
                    save_checkpoint()
                break
    finally:
        if train_player is not None:
            train_player.cleanup()
        writer.close()

    return {"steps": steps, "epochs": epoch_idx, "state_file": state_file}


def main():
    train()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
