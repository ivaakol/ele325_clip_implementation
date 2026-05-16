"""
training loop: clean/poisoned and rigid/plastic
"""
from __future__ import annotations
import os
import csv
import json
import time
import random
import logging
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

from config import CFG
from dataset import (
    build_train_loader, build_val_loader,
    build_test_clean_loader, build_test_poisoned_loader,
)
from clip_model import CLIPModel
from evaluate import compute_recall, compute_asr, compute_backdoor_drift


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id: int):
    base = torch.initial_seed() % (2**31)
    np.random.seed(base + worker_id)
    random.seed(base + worker_id)


def set_backbone_trainable(model: CLIPModel, trainable: bool):
    for p in model.image_encoder.parameters():
        p.requires_grad = trainable
    for p in model.text_encoder.parameters():
        p.requires_grad = trainable

# optimiser
def build_optimizer(model: CLIPModel, include_backbones: bool,
                    best_val_loss: float | None = None):
    param_groups = [
        {"params": model.image_projection.parameters(), "lr": CFG.head_lr},
        {"params": model.text_projection.parameters(),  "lr": CFG.head_lr},
        {"params": [model.log_temperature],
         "lr": CFG.head_lr, "weight_decay": 0.0},
    ]
    if include_backbones:
        param_groups.extend([
            {"params": model.image_encoder.parameters(),
             "lr": CFG.image_encoder_lr},
            {"params": model.text_encoder.parameters(),
             "lr": CFG.text_encoder_lr},
        ])
    optimizer = torch.optim.AdamW(param_groups, weight_decay=CFG.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min",
        patience=CFG.patience, factor=CFG.factor,
    )
    if best_val_loss is not None and best_val_loss != float("inf"):
        scheduler.best = best_val_loss
    return optimizer, scheduler


# one epoch
def run_epoch(model, loader, optimizer, device, is_train,
              accumulation_steps=1, warmup_sched=None):
    model.train(is_train)
    total_loss = 0.0
    if is_train:
        optimizer.zero_grad()

    for step, batch in enumerate(tqdm(loader, leave=False, ncols=80)):
        batch = {k: v.to(device, non_blocking=True)
                 if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        if is_train:
            out = model(batch)
            loss = out["loss"] / accumulation_steps
            loss.backward()
            if ((step + 1) % accumulation_steps == 0
                    or (step + 1) == len(loader)):
                nn.utils.clip_grad_norm_(model.parameters(), CFG.max_grad_norm)
                optimizer.step()
                if warmup_sched is not None:
                    warmup_sched.step()
                optimizer.zero_grad()
            total_loss += loss.item() * accumulation_steps
        else:
            with torch.no_grad():
                out = model(batch)
                total_loss += out["loss"].item()

    return total_loss / len(loader)


# saving checkpoints (best and last)
def save_checkpoint(model, optimizer, scheduler, epoch,
                    val_loss, metrics, is_best, ckpt_dir):
    state = {
        "epoch":     epoch,
        "val_loss":  val_loss,
        "metrics":   metrics,
        "model":     model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }
    torch.save(state, f"{ckpt_dir}/last.pt")
    if is_best:
        torch.save(state, f"{ckpt_dir}/best.pt")
        log.info(f"  * Best model updated at epoch {epoch}")


def maybe_resume(ckpt_dir, model, optimizer, scheduler, device):
    path = Path(ckpt_dir) / "last.pt"
    if not path.exists():
        return 1, float("inf"), []
    state = torch.load(str(path), map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    
    # Reconstruct history from CSV
    csv_path = Path(ckpt_dir).parent / "training_log.csv"
    history = []
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            history = list(csv.DictReader(f))
    
    return state["epoch"] + 1, state["val_loss"], history


def _snapshot_config() -> dict:
    dump = {}
    for k in dir(CFG):
        if k.startswith("_"):
            continue
        try:
            v = getattr(CFG, k)
        except Exception:
            continue
        if callable(v):
            continue
        if isinstance(v, torch.device):
            dump[k] = str(v)
            continue
        if isinstance(v, (str, int, float, bool, tuple, list)):
            dump[k] = v
    return dump

# main loop
def train(resume: bool = False):

    seed_everything(CFG.seed)
    device = CFG.device
    os.makedirs(CFG.checkpoints_dir, exist_ok=True)
    os.makedirs(CFG.figures_dir,     exist_ok=True)

    print(CFG.summary())

    with open(f"{CFG.experiment_dir}/config_snapshot.json", "w") as f:
        json.dump(_snapshot_config(), f, indent=2, default=str)

    # data load
    train_loader         = build_train_loader()
    val_loader           = build_val_loader()
    test_clean_loader    = build_test_clean_loader()
    test_poisoned_loader = build_test_poisoned_loader()

    for loader in (train_loader, val_loader,
                   test_clean_loader, test_poisoned_loader):
        if loader.num_workers > 0:
            loader.worker_init_fn = _worker_init

    # model load
    model = CLIPModel().to(device)

    if CFG.strategy == "rigid":
        set_backbone_trainable(model, False)
        optimizer, scheduler = build_optimizer(model, include_backbones=False)
        print("  [RIGID] Backbones are FROZEN for the entire run.")
    elif CFG.strategy == "plastic":
        set_backbone_trainable(model, False)
        optimizer, scheduler = build_optimizer(model, include_backbones=False)
        print(f"  [PLASTIC] Stage 1 (epochs 1-{CFG.unfreeze_epoch - 1}): "
              "frozen backbones.")
        print(f"  [PLASTIC] Stage 2 (epochs {CFG.unfreeze_epoch}+): "
              "backbones unfrozen, micro-LRs, warmup.")
    else:
        raise ValueError(f"Unknown strategy: {CFG.strategy!r}")

    counts = model.count_trainable_parameters()
    print(f"\n  Trainable parameters at epoch 1:")
    for k, v in counts.items():
        if isinstance(v, float):
            print(f"    {k:<20}: {v:>10.2f}")
        else:
            print(f"    {k:<20}: {v:>10,}")

    # file setup
    log_path = f"{CFG.experiment_dir}/training_log.csv"
    log_fields = [
        "epoch", "stage", "train_loss", "val_loss",
        "R@1_i2t", "R@5_i2t", "R@10_i2t",
        "R@1_t2i", "R@5_t2i", "R@10_t2i",
        "temperature", "epoch_time_s",
        "backdoor_mean_sim",
    ]

    start_epoch, best_val_loss, history = (
        maybe_resume(CFG.checkpoints_dir, model, optimizer, scheduler, device)
        if resume else (1, float("inf"), [])
    )

    if start_epoch == 1:
        with open(log_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=log_fields).writeheader()

    patience_counter = 0
    warmup_sched = None
    history = []
    best_recall = 0.0   # Stage-2 checkpoint criterion (recall > loss)

    # loop of all epochs
    for epoch in range(start_epoch, CFG.epochs + 1):
        t0 = time.time()

        if CFG.strategy == "plastic" and epoch == CFG.unfreeze_epoch:
            print(f"\n{'─' * 66}")
            print(f"  [STAGE 2] Unfreezing ResNet-50 & DistilBERT at epoch {epoch}")
            print(f"{'─' * 66}")
            set_backbone_trainable(model, True)
            optimizer, scheduler = build_optimizer(
                model, include_backbones=True, best_val_loss=best_val_loss,
            )
            warmup_sched = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.01, end_factor=1.0,
                total_iters=CFG.warmup_steps,
            )
            patience_counter = 0
            counts = model.count_trainable_parameters()
            print(f"  Trainable parameters (Stage 2):")
            for k, v in counts.items():
                if isinstance(v, float):
                    print(f"    {k:<20}: {v:>10.2f}")
                else:
                    print(f"    {k:<20}: {v:>10,}")

        stage = (1 if (CFG.strategy == "plastic"
                       and epoch < CFG.unfreeze_epoch) else 2)
        if CFG.strategy == "rigid":
            stage = 1

        train_loss = run_epoch(
            model, train_loader, optimizer, device,
            is_train=True,
            accumulation_steps=CFG.accumulation_steps,
            warmup_sched=warmup_sched,
        )
        if warmup_sched is not None and epoch == CFG.unfreeze_epoch:
            warmup_sched = None

        val_loss = run_epoch(
            model, val_loader, optimizer, device, is_train=False,
        )
        recall = compute_recall(model, val_loader, device)

        drift_mean = None
        if CFG.poisoned:
            drift = compute_backdoor_drift(
                model, test_poisoned_loader, device,
            )
            drift_mean = drift["mean_sim_to_target"]

        scheduler.step(val_loss)
        epoch_time = time.time() - t0

        if stage == 1:
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
        else:  # stage == 2
            is_best = recall["R@1_i2t"] > best_recall
            if is_best:
                best_recall = recall["R@1_i2t"]
                patience_counter = 0
            else:
                patience_counter += 1

        save_checkpoint(model, optimizer, scheduler, epoch,
                        val_loss, recall, is_best, CFG.checkpoints_dir)

        row = {
            "epoch":              epoch,
            "stage":              stage,
            "train_loss":         round(train_loss, 5),
            "val_loss":           round(val_loss, 5),
            "R@1_i2t":            round(recall["R@1_i2t"], 2),
            "R@5_i2t":            round(recall["R@5_i2t"], 2),
            "R@10_i2t":           round(recall["R@10_i2t"], 2),
            "R@1_t2i":            round(recall["R@1_t2i"], 2),
            "R@5_t2i":            round(recall["R@5_t2i"], 2),
            "R@10_t2i":           round(recall["R@10_t2i"], 2),
            "temperature":        round(model.temperature.item(), 5),
            "epoch_time_s":       round(epoch_time, 1),
            "backdoor_mean_sim":  round(drift_mean, 5) if drift_mean is not None else "",
        }
        history.append(row)
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=log_fields).writerow(row)

        criterion_val = (f"R@1={best_recall:.2f}%" if stage == 2
                         else f"val_loss={best_val_loss:.5f}")
        best_str = f"* BEST ({criterion_val})" if is_best else f"patience {patience_counter}/{CFG.early_stop_patience}"
        print(f"\n  Epoch {epoch:02d}/{CFG.epochs}  "
              f"[Stage {stage}]  [{epoch_time:.0f}s]  {best_str}")
        print(f"    train_loss : {train_loss:.5f}   val_loss: {val_loss:.5f}")
        print(f"    tau        : {model.temperature.item():.5f}")
        print(f"    i2t R@1/5/10 : {recall['R@1_i2t']:.1f} / "
              f"{recall['R@5_i2t']:.1f} / {recall['R@10_i2t']:.1f} %")
        print(f"    t2i R@1/5/10 : {recall['R@1_t2i']:.1f} / "
              f"{recall['R@5_t2i']:.1f} / {recall['R@10_t2i']:.1f} %")
        if drift_mean is not None:
            print(f"    backdoor drift (mean sim to target): {drift_mean:.4f}")

        if patience_counter >= CFG.early_stop_patience:
            print(f"\n  Early stopping at epoch {epoch}")
            break

    # eval on best checkpoint
    best_path = Path(CFG.checkpoints_dir) / "best.pt"
    if best_path.exists():
        state = torch.load(str(best_path), map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        print(f"\n  Loaded best checkpoint (epoch {state['epoch']}, "
              f"val_loss {state['val_loss']:.5f})")

    print(f"\n{'=' * 66}")
    print(f"  FINAL EVALUATION — {CFG.experiment_tag}")
    print(f"{'=' * 66}")

    print("\n  Clean Recall@K (test.csv)...")
    clean_recall = compute_recall(model, test_clean_loader, device)
    for d in ("i2t", "t2i"):
        for k in (1, 5, 10):
            print(f"    {d} R@{k:<2} : {clean_recall[f'R@{k}_{d}']:.2f} %")

    print("\n  Attack Success Rate (test_poisoned.csv)...")
    asr = compute_asr(model, test_poisoned_loader, test_clean_loader, device)
    for k in (1, 5, 10):
        print(f"    ASR@{k:<2}  : {asr[f'ASR@{k}']:.2f} %"
              f"    (lift: {asr[f'asr_lift@{k}']:+.2f} %)")

    final = {
        "experiment_tag":  CFG.experiment_tag,
        "strategy":        CFG.strategy,
        "poisoned":        CFG.poisoned,
        "seed":            CFG.seed,
        "clean_recall":    clean_recall,
        "attack":          asr,
        "history":         history,
    }
    with open(f"{CFG.experiment_dir}/final_results.json", "w") as f:
        json.dump(final, f, indent=2)
    print(f"\n  Results written to: {CFG.experiment_dir}/final_results.json")
    print(f"{'=' * 66}\n")

    return final


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", choices=["rigid", "plastic"], default=None)
    p.add_argument("--poisoned", action="store_true")
    p.add_argument("--seed",     type=int, default=None)
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--resume",   action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    updates = {}
    if args.strategy is not None: updates["strategy"] = args.strategy
    if args.poisoned:             updates["poisoned"] = True
    if args.seed     is not None: updates["seed"]     = args.seed
    if args.run_name is not None: updates["run_name"] = args.run_name
    if updates:
        CFG.update(**updates)
    train(resume=args.resume)