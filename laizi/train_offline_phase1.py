# coding=utf-8
"""Offline Phase 1 training (AWR / BC + ValueHead) on `~/suphx/laizi_data`."""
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
    parameter_count,
    resolve_device,
    tqdm,
)
from laizi.config import get_config_path, load_toml
from laizi.consts import obs_shape
from laizi.dataset import LaiziFileDatasetsIter, build_or_load_file_index, worker_init_fn
from laizi.lr_scheduler import LinearWarmUpCosineAnnealingLR
from laizi.model import build_models
from laizi.player import TestPlayer
from laizi.reward_calculator import (
    RewardStandardizer,
    create_shared_stats,
    export_shared_stats_dict,
    load_shared_stats_dict,
)


def evaluate_validation(
    brain,
    policy_net,
    value_net,
    val_files,
    dataset_cfg: dict,
    batch_size: int,
    max_batches: int,
    device: torch.device,
):
    if not val_files or max_batches <= 0:
        return None
    brain.eval()
    policy_net.eval()
    value_net.eval()

    val_ds = LaiziFileDatasetsIter(
        val_files,
        exchange_mode=dataset_cfg.get("exchange_mode", "post"),
        skip_single_action=dataset_cfg.get("skip_single_action", True),
        file_batch_size=min(16, max(1, dataset_cfg.get("file_batch_size", 16))),
        reserve_ratio=0.0,
        num_epochs=1,
        enable_augmentation=False,
        shuffle=False,
        seed=dataset_cfg.get("seed", 42),
    )
    loader = DataLoader(val_ds, batch_size=batch_size, drop_last=False, num_workers=0)

    total_nll = 0.0
    total_acc = 0.0
    total_v_mae = 0.0
    total_samples = 0

    with torch.inference_mode():
        for b_idx, batch in enumerate(loader):
            if b_idx >= max_batches:
                break
            obs, actions, masks, returns, _, _ = batch
            obs = obs.to(dtype=torch.float32, device=device)
            actions = actions.to(dtype=torch.int64, device=device)
            masks = masks.to(dtype=torch.bool, device=device)
            returns = returns.to(dtype=torch.float32, device=device)

            phi = brain(obs)
            logits = policy_net.forward_logits(phi, masks)
            v_pred = value_net(phi)
            dist = Categorical(logits=logits)
            nll = -dist.log_prob(actions)
            preds = logits.argmax(dim=-1)

            bsz = obs.shape[0]
            total_nll += float(nll.sum().item())
            total_acc += float((preds == actions).float().sum().item())
            total_v_mae += float((v_pred - returns).abs().sum().item())
            total_samples += bsz

    brain.train()
    policy_net.train()
    value_net.train()

    if total_samples == 0:
        return None
    return {
        "nll": total_nll / total_samples,
        "top1_acc": total_acc / total_samples,
        "value_mae": total_v_mae / total_samples,
    }


def train(cfg: Optional[dict] = None) -> dict:
    if cfg is None:
        cfg = load_toml(get_config_path())

    ctrl = cfg["control"]
    version = ctrl.get("version", 4)
    batch_size = int(ctrl["batch_size"])
    opt_step_every = int(ctrl.get("opt_step_every", 1))
    save_every = int(ctrl["save_every"])
    val_every = int(ctrl.get("val_every", save_every))
    val_batches = int(ctrl.get("val_batches", 20))
    test_every = int(ctrl["test_every"])
    max_train_steps = int(ctrl.get("max_steps", 0) or 0)
    test_games = int(cfg["test_play"]["games"])

    assert save_every % opt_step_every == 0
    assert test_every % save_every == 0

    device = resolve_device(ctrl.get("device", "cuda:0"), default="cuda:0")
    torch.backends.cudnn.benchmark = bool(ctrl.get("enable_cudnn_benchmark", False))
    enable_amp = bool(ctrl.get("enable_amp", False)) and device.type == "cuda"
    enable_compile = bool(ctrl.get("enable_compile", False))

    ds_cfg = cfg["dataset"]
    num_workers = int(ds_cfg.get("num_workers", 0))
    optim_cfg = cfg["optim"]
    pol_cfg = cfg["policy"]

    offline_mode = pol_cfg.get("offline_mode", "awr_value")
    awr_beta = float(pol_cfg.get("awr_beta", 1.0))
    awr_clip = pol_cfg.get("awr_clip", 20.0)
    value_warmup_steps = int(pol_cfg.get("value_warmup_steps", 500))
    value_coef = float(pol_cfg.get("value_coef", 0.5))
    detach_value_backbone = bool(pol_cfg.get("detach_value_backbone", False))

    brain, policy_net, value_net = build_models(cfg, device)
    all_models = (brain, policy_net, value_net)
    if enable_compile:
        for m in all_models:
            m.compile()

    logging.info(f"version: {version} | offline_mode: {offline_mode}")
    logging.info(f"obs shape: {obs_shape(version)}")
    logging.info(f"brain params: {parameter_count(brain):,}")
    logging.info(f"policy params: {parameter_count(policy_net):,}")
    logging.info(f"value params: {parameter_count(value_net):,}")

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
    loaded_data_progress = None

    if os.path.exists(state_file):
        state = torch.load(state_file, weights_only=False, map_location=device)
        ts = datetime.fromtimestamp(state["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
        logging.info(f"loaded checkpoint from {state_file} ({ts})")
        brain.load_state_dict(state["mortal"])
        policy_net.load_state_dict(state["policy_net"])
        if "value_net" in state:
            value_net.load_state_dict(state["value_net"])
        if not state.get("config", {}).get("control", {}).get("online", False):
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            load_shared_stats_dict(shared_stats, state.get("shared_stats"))
            loaded_data_progress = state.get("data_progress")
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        best_perf = state.get("best_perf", best_perf)
        steps = int(state.get("steps", 0))

    if max_train_steps > 0 and steps >= max_train_steps:
        logging.info(
            f"checkpoint already at step {steps:,} >= max_steps ({max_train_steps:,}); skipping offline training"
        )
        return {"steps": steps, "state_file": state_file, "best_state_file": best_state_file}

    if device.type == "cuda":
        logging.info(f"device: {device} ({torch.cuda.get_device_name(device)})")
    else:
        logging.info(f"device: {device}")

    train_files, val_files = build_or_load_file_index(ds_cfg)
    logging.info(f"dataset split: {len(train_files):,} train files | {len(val_files):,} val files")
    if not train_files:
        raise RuntimeError("No training replay files found; check [dataset] in config.toml")

    test_player = TestPlayer(cfg)
    writer = SummaryWriter(ctrl["tensorboard_dir"])
    optimizer.zero_grad(set_to_none=True)

    stats = {
        "exp_adv": 0.0,
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "loss": 0.0,
        "top1_acc": 0.0,
    }
    stats_batches = 0
    accum_steps = 0
    max_grad_norm = float(optim_cfg.get("max_grad_norm", 0.0))

    ds_seed = int(ds_cfg.get("seed", 42))
    exchange_mode = ds_cfg.get("exchange_mode", "post")
    enable_aug = bool(ds_cfg.get("enable_augmentation", False))
    aug_first = bool(ds_cfg.get("augmented_first", False))
    start_pass = 0
    start_file_idx = 0
    start_skip_samples = 0
    if isinstance(loaded_data_progress, dict):
        if (
            loaded_data_progress.get("file_count") == len(train_files)
            and loaded_data_progress.get("seed") == ds_seed
            and loaded_data_progress.get("exchange_mode") == exchange_mode
            and bool(loaded_data_progress.get("enable_augmentation", False)) == enable_aug
            and bool(loaded_data_progress.get("augmented_first", False)) == aug_first
        ):
            start_pass = max(0, int(loaded_data_progress.get("pass_idx", 0)))
            start_file_idx = max(0, int(loaded_data_progress.get("file_idx", 0)))
            start_skip_samples = max(0, int(loaded_data_progress.get("skip_samples", 0)))
            logging.info(
                f"resuming offline dataset at pass={start_pass}, file_idx={start_file_idx}, "
                f"skip_samples={start_skip_samples}"
            )
        else:
            logging.warning(
                "offline dataset config or file list changed since checkpoint; restarting data stream from pass 0"
            )

    file_data = LaiziFileDatasetsIter(
        train_files,
        exchange_mode=exchange_mode,
        skip_single_action=ds_cfg.get("skip_single_action", True),
        file_batch_size=ds_cfg.get("file_batch_size", 32),
        reserve_ratio=ds_cfg.get("reserve_ratio", 0.1),
        shuffle_buffer_size=ds_cfg.get("shuffle_buffer_size", 4096),
        num_epochs=ds_cfg.get("num_epochs", 1),
        enable_augmentation=enable_aug,
        augmented_first=aug_first,
        shuffle=True,
        seed=ds_seed,
        start_pass=start_pass,
        start_file_idx=start_file_idx,
        start_skip_samples=start_skip_samples,
        return_progress=True,
    )
    loader_kwargs = dict(
        dataset=file_data,
        batch_size=batch_size,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    if num_workers > 0:
        loader_kwargs["worker_init_fn"] = worker_init_fn
        loader_kwargs["persistent_workers"] = True

    data_loader = DataLoader(**loader_kwargs)
    pb = tqdm(total=save_every, desc="OFFLINE-TRAIN", initial=steps % save_every)

    active_workers = max(1, num_workers)
    worker_pos = {w: (start_pass, start_file_idx) for w in range(active_workers)}
    watermark = (start_pass, start_file_idx)
    chunk_sample_counts = {}
    if start_skip_samples > 0:
        chunk_sample_counts[watermark] = start_skip_samples
    saved_at_current_step = True

    def current_data_progress() -> dict:
        return {
            "pass_idx": int(watermark[0]),
            "file_idx": int(watermark[1]),
            "skip_samples": int(sum(chunk_sample_counts.values())),
            "file_count": len(train_files),
            "seed": ds_seed,
            "exchange_mode": exchange_mode,
            "enable_augmentation": enable_aug,
            "augmented_first": aug_first,
        }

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
        stats_dict = export_shared_stats_dict(shared_stats, writer=writer, steps=steps)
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
            "config": cfg,
            "shared_stats": stats_dict,
            "data_progress": current_data_progress(),
        }
        atomic_torch_save(ckpt, state_file)
        if not os.path.exists(best_state_file):
            atomic_copy_file(state_file, best_state_file)
        saved_at_current_step = True
        return ckpt

    hit_max_steps = False
    ran_batches = False
    for batch in data_loader:
        if max_train_steps > 0 and steps >= max_train_steps:
            hit_max_steps = True
            break
        ran_batches = True
        obs, actions, masks, returns, _, _, worker_ids, pass_idxs, file_idxs = batch
        obs = obs.to(dtype=torch.float32, device=device, non_blocking=True)
        actions = actions.to(dtype=torch.int64, device=device, non_blocking=True)
        masks = masks.to(dtype=torch.bool, device=device, non_blocking=True)
        returns = returns.to(dtype=torch.float32, device=device, non_blocking=True)
        assert masks[torch.arange(obs.shape[0], device=device), actions].all()

        with torch.autocast(device.type, enabled=enable_amp):
            phi = brain(obs)
            logits = policy_net.forward_logits(phi, masks)
            v_in = phi.detach() if detach_value_backbone else phi
            v_pred = value_net(v_in)
            dist = Categorical(logits=logits.float())
            log_prob = dist.log_prob(actions)

            if offline_mode == "bc":
                exp_adv = torch.ones_like(returns)
            elif offline_mode == "awr_return":
                adv = standardizer.update_and_standardize_tensor(returns)
                exp_adv = torch.exp(adv / awr_beta)
                if awr_clip is not None:
                    exp_adv = torch.clamp(exp_adv, max=float(awr_clip))
            elif offline_mode == "awr_value":
                alpha = min(1.0, float(steps) / float(max(1, value_warmup_steps)))
                raw_adv = returns - alpha * v_pred.detach().float()
                adv = standardizer.update_and_standardize_tensor(raw_adv)
                exp_adv = torch.exp(adv / awr_beta)
                if awr_clip is not None:
                    exp_adv = torch.clamp(exp_adv, max=float(awr_clip))
            else:
                raise ValueError(f"Unknown offline_mode: {offline_mode!r}")

            policy_loss = -(exp_adv * log_prob).mean()
            value_loss = F.smooth_l1_loss(v_pred.float(), returns)
            loss = policy_loss + value_coef * value_loss

        scaler.scale(loss / opt_step_every).backward()

        with torch.inference_mode():
            stats["exp_adv"] += float(exp_adv.mean().item())
            stats["policy_loss"] += float(policy_loss.item())
            stats["value_loss"] += float(value_loss.item())
            stats["loss"] += float(loss.item())
            stats["top1_acc"] += float((logits.argmax(dim=-1) == actions).float().mean().item())

        steps += 1
        saved_at_current_step = False
        for w, p, f_idx in zip(worker_ids.tolist(), pass_idxs.tolist(), file_idxs.tolist()):
            pos = (p, f_idx)
            if pos > worker_pos.get(w, (0, 0)):
                worker_pos[w] = pos
            chunk_sample_counts[pos] = chunk_sample_counts.get(pos, 0) + 1
        new_watermark = min(worker_pos.values())
        if new_watermark > watermark:
            watermark = new_watermark
            for k in list(chunk_sample_counts):
                if k < watermark:
                    del chunk_sample_counts[k]

        accum_steps += 1
        stats_batches += 1
        if accum_steps >= opt_step_every:
            flush_optimizer(1.0)
        pb.update(1)

        if steps % val_every == 0:
            val_metrics = evaluate_validation(
                brain, policy_net, value_net, val_files, ds_cfg, batch_size, val_batches, device
            )
            if val_metrics is not None:
                logging.info(
                    f"[VAL step {steps:,}] nll={val_metrics['nll']:.4f} "
                    f"acc={val_metrics['top1_acc']:.2%} v_mae={val_metrics['value_mae']:.3f}"
                )
                writer.add_scalar("val/nll", val_metrics["nll"], steps)
                writer.add_scalar("val/top1_acc", val_metrics["top1_acc"], steps)
                writer.add_scalar("val/value_mae", val_metrics["value_mae"], steps)

        if steps % save_every == 0:
            pb.close()
            denom = max(1, stats_batches)
            for k in stats:
                writer.add_scalar(f"train/{k}", stats[k] / denom, steps)
                stats[k] = 0.0
            stats_batches = 0
            writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], steps)
            writer.flush()

            save_checkpoint()
            logging.info(f"saved checkpoint at step {steps:,} -> {state_file}")

            if steps % test_every == 0:
                stat = test_player.test_play(test_games, brain, policy_net, device)
                brain.train()
                policy_net.train()
                value_net.train()

                logging.info(f"[TEST step {steps:,}] {stat.summary_str()}")
                writer.add_scalar("test_play/avg_score", stat.avg_score, steps)
                writer.add_scalar("test_play/pair_win_rate", stat.pair_win_rate, steps)
                writer.add_scalars(
                    "test_play/outcome",
                    {"win": stat.win_rate, "draw": stat.draw_rate, "loss": stat.loss_rate},
                    steps,
                )
                writer.add_scalars(
                    "test_play/behavior",
                    {
                        "zimo": stat.zimo_rate,
                        "ron": stat.ron_rate,
                        "dianpao": stat.dianpao_rate,
                        "furo": stat.furo_rate,
                    },
                    steps,
                )
                writer.add_scalar("test_play/avg_win_fan", stat.avg_win_fan, steps)
                writer.flush()

                if stat.avg_score >= best_perf["avg_score"]:
                    past = best_perf["avg_score"]
                    best_perf["avg_score"] = stat.avg_score
                    best_perf["pair_win_rate"] = stat.pair_win_rate
                    save_checkpoint()
                    atomic_copy_file(state_file, best_state_file)
                    logging.info(
                        f"new best record: {past:+.3f} -> {stat.avg_score:+.3f} pt/g, "
                        f"saved to {best_state_file}"
                    )

            if max_train_steps > 0 and steps >= max_train_steps:
                hit_max_steps = True
                break
            pb = tqdm(total=save_every, desc="OFFLINE-TRAIN")

        if max_train_steps > 0 and steps >= max_train_steps:
            hit_max_steps = True
            pb.close()
            if not saved_at_current_step:
                save_checkpoint()
            break

    pb.close()
    if accum_steps > 0:
        flush_optimizer(float(opt_step_every) / float(accum_steps))
    if ran_batches and not hit_max_steps:
        watermark = (file_data.total_passes(), 0)
        chunk_sample_counts.clear()
        saved_at_current_step = False
    if ran_batches and steps > 0 and not saved_at_current_step:
        save_checkpoint()
    writer.close()
    gc.collect()
    return {"steps": steps, "state_file": state_file, "best_state_file": best_state_file}


def main():
    train()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
