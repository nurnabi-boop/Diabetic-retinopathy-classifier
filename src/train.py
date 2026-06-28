"""Training entry point.

Pipeline:

  python -m src.train --smoke-test                       # 200 samples, 2 epochs, single fold
  python -m src.train --folds 0                          # train fold 0 only, full schedule
  python -m src.train --folds 0 1 2 3 4                  # full 5-fold CV
  python -m src.train --head ordinal --folds 0           # ordinal-regression variant

W&B is enabled if WANDB_API_KEY is set (and --no-wandb is not passed).
Per-fold checkpoints land in models/fold{k}.pt with the best val QWK.
"""
from __future__ import annotations

import argparse
import os
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import (
    APTOSDataset,
    NUM_CLASSES,
    class_weights,
    load_train_df,
    make_folds,
    split_by_fold,
    train_transforms,
    val_transforms,
)
from src.evaluate import EvalReport, evaluate, plot_confusion_matrix
from src.model import DRModel, ModelConfig, build_loss


@dataclass
class TrainConfig:
    data_dir: str = "data/aptos2019-blindness-detection"
    image_size: int = 384
    ben_size: int = 512
    batch_size: int = 16
    num_workers: int = 4
    epochs: int = 25
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 1
    n_splits: int = 5
    folds: tuple[int, ...] = (0,)
    head: str = "softmax"
    backbone: str = "tf_efficientnet_b3.ns_jft_in1k"
    pretrained: bool = True
    mixup_alpha: float = 0.2
    label_smoothing: float = 0.0
    early_stop_patience: int = 5
    smoke_test: bool = False
    smoke_n: int = 200
    smoke_epochs: int = 2
    seed: int = 42
    cache: bool = False
    no_wandb: bool = False
    out_dir: str = "models"
    results_dir: str = "results"


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=TrainConfig.data_dir)
    p.add_argument("--image-size", type=int, default=TrainConfig.image_size)
    p.add_argument("--ben-size", type=int, default=TrainConfig.ben_size)
    p.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    p.add_argument("--num-workers", type=int, default=TrainConfig.num_workers)
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--lr", type=float, default=TrainConfig.lr)
    p.add_argument("--weight-decay", type=float, default=TrainConfig.weight_decay)
    p.add_argument("--warmup-epochs", type=int, default=TrainConfig.warmup_epochs)
    p.add_argument("--n-splits", type=int, default=TrainConfig.n_splits)
    p.add_argument("--folds", type=int, nargs="+", default=list(TrainConfig.folds))
    p.add_argument("--head", choices=["softmax", "ordinal"], default=TrainConfig.head)
    p.add_argument("--backbone", default=TrainConfig.backbone)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--mixup-alpha", type=float, default=TrainConfig.mixup_alpha)
    p.add_argument(
        "--label-smoothing", type=float, default=TrainConfig.label_smoothing
    )
    p.add_argument(
        "--early-stop-patience", type=int, default=TrainConfig.early_stop_patience
    )
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--smoke-n", type=int, default=TrainConfig.smoke_n)
    p.add_argument("--smoke-epochs", type=int, default=TrainConfig.smoke_epochs)
    p.add_argument("--seed", type=int, default=TrainConfig.seed)
    p.add_argument("--cache", action="store_true")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--out-dir", default=TrainConfig.out_dir)
    p.add_argument("--results-dir", default=TrainConfig.results_dir)
    args = p.parse_args()

    return TrainConfig(
        data_dir=args.data_dir,
        image_size=args.image_size,
        ben_size=args.ben_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        n_splits=args.n_splits,
        folds=tuple(args.folds),
        head=args.head,
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        mixup_alpha=args.mixup_alpha,
        label_smoothing=args.label_smoothing,
        early_stop_patience=args.early_stop_patience,
        smoke_test=args.smoke_test,
        smoke_n=args.smoke_n,
        smoke_epochs=args.smoke_epochs,
        seed=args.seed,
        cache=args.cache,
        no_wandb=args.no_wandb,
        out_dir=args.out_dir,
        results_dir=args.results_dir,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def mixup(
    x: torch.Tensor, y: torch.Tensor, alpha: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Standard mixup. Returns (x', y_a, y_b, lam)."""
    if alpha <= 0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    mixed = lam * x + (1 - lam) * x[idx]
    return mixed, y, y[idx], lam


def warmup_cosine_lambda(epoch: int, warmup: int, total: int) -> float:
    """LR multiplier: linear warmup then cosine decay to ~0."""
    if epoch < warmup:
        return (epoch + 1) / max(1, warmup)
    progress = (epoch - warmup) / max(1, total - warmup)
    return 0.5 * (1 + np.cos(np.pi * progress))


def train_one_epoch(
    model: DRModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    mixup_alpha: float,
    scaler: torch.cuda.amp.GradScaler | None,
) -> float:
    model.train()
    running = 0.0
    n_samples = 0
    pbar = tqdm(loader, desc="train", leave=False)
    use_amp = scaler is not None and device.type == "cuda"

    for x, y in pbar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        x_mix, y_a, y_b, lam = mixup(x, y, mixup_alpha)
        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.cuda.amp.autocast():
                logits = model(x_mix)
                loss = lam * loss_fn(logits, y_a) + (1 - lam) * loss_fn(logits, y_b)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x_mix)
            loss = lam * loss_fn(logits, y_a) + (1 - lam) * loss_fn(logits, y_b)
            loss.backward()
            optimizer.step()

        bs = x.size(0)
        running += loss.item() * bs
        n_samples += bs
        pbar.set_postfix(loss=f"{running / n_samples:.4f}")

    return running / max(1, n_samples)


@torch.no_grad()
def validate(
    model: DRModel,
    loader: DataLoader,
    device: torch.device,
) -> tuple[EvalReport, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    for x, y in tqdm(loader, desc="val", leave=False):
        x = x.to(device, non_blocking=True)
        logits = model(x)
        all_logits.append(logits.cpu())
        all_labels.append(y)

    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    preds = model.predict_class(logits).numpy()
    proba = model.predict_proba(logits).numpy()
    y_true = labels.numpy()

    report = evaluate(y_true, preds, proba)
    return report, y_true, preds, proba


def maybe_init_wandb(cfg: TrainConfig, fold: int):
    if cfg.no_wandb or not os.environ.get("WANDB_API_KEY"):
        return None
    try:
        import wandb
    except ImportError:
        return None
    return wandb.init(
        project=os.environ.get("WANDB_PROJECT", "dr-detection"),
        entity=os.environ.get("WANDB_ENTITY") or None,
        name=f"{cfg.backbone}-{cfg.head}-fold{fold}",
        config=asdict(cfg) | {"fold": fold},
        reinit=True,
    )


def train_fold(cfg: TrainConfig, df: pd.DataFrame, fold: int) -> EvalReport:
    train_df, val_df = split_by_fold(df, fold)

    if cfg.smoke_test:
        # Stratified subset so all classes are represented in the smoke test.
        per_class = max(1, cfg.smoke_n // NUM_CLASSES)
        train_df = (
            train_df.groupby("diagnosis", group_keys=False)
            .apply(lambda g: g.sample(min(len(g), per_class), random_state=cfg.seed))
            .reset_index(drop=True)
        )
        val_df = val_df.sample(min(len(val_df), 100), random_state=cfg.seed).reset_index(
            drop=True
        )
        print(f"[smoke] train={len(train_df)} val={len(val_df)}")

    train_ds = APTOSDataset(
        train_df,
        transform=train_transforms(cfg.image_size),
        image_size=cfg.image_size,
        ben_size=cfg.ben_size,
        cache_preprocessed=cfg.cache,
    )
    val_ds = APTOSDataset(
        val_df,
        transform=val_transforms(cfg.image_size),
        image_size=cfg.image_size,
        ben_size=cfg.ben_size,
        cache_preprocessed=cfg.cache,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DRModel(
        ModelConfig(
            backbone=cfg.backbone, pretrained=cfg.pretrained, head=cfg.head
        )
    ).to(device)

    weights = class_weights(train_df["diagnosis"].values).to(device)
    loss_fn = build_loss(cfg.head, weights)
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_epochs = cfg.smoke_epochs if cfg.smoke_test else cfg.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda e: warmup_cosine_lambda(e, cfg.warmup_epochs, total_epochs),
    )
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    run = maybe_init_wandb(cfg, fold)
    best_qwk = -1.0
    best_report: EvalReport | None = None
    since_improve = 0
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(cfg.out_dir) / f"fold{fold}.pt"

    for epoch in range(total_epochs):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device, cfg.mixup_alpha, scaler
        )
        report, y_true, preds, _ = validate(model, val_loader, device)
        scheduler.step()
        elapsed = time.time() - t0

        log = {
            "fold": fold,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_qwk": report.qwk,
            "val_macro_f1": report.macro_f1,
            "val_macro_auc": report.macro_auc,
            "lr": scheduler.get_last_lr()[0],
            "epoch_time_s": elapsed,
        }
        print(
            f"fold {fold} epoch {epoch:02d}: "
            f"loss={train_loss:.4f} qwk={report.qwk:.4f} "
            f"macroF1={report.macro_f1:.4f} ({elapsed:.1f}s)"
        )
        if run is not None:
            run.log(log)

        if report.qwk > best_qwk:
            best_qwk = report.qwk
            best_report = report
            since_improve = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "cfg": asdict(cfg),
                    "fold": fold,
                    "epoch": epoch,
                    "val_qwk": report.qwk,
                },
                ckpt_path,
            )
        else:
            since_improve += 1
            if since_improve >= cfg.early_stop_patience and not cfg.smoke_test:
                print(f"early stop at epoch {epoch} (no improve in {since_improve})")
                break

    assert best_report is not None
    cm_path = Path(cfg.results_dir) / f"confusion_fold{fold}.png"
    plot_confusion_matrix(best_report.confusion, cm_path)
    print(f"fold {fold} best:\n{best_report.pretty()}")
    if run is not None:
        run.summary["best_qwk"] = best_qwk
        run.finish()

    return best_report


def main() -> None:
    load_dotenv()
    cfg = parse_args()
    set_seed(cfg.seed)

    df = load_train_df(cfg.data_dir)
    df = make_folds(df, n_splits=cfg.n_splits, seed=cfg.seed)
    print(f"loaded {len(df)} samples, class counts: {df['diagnosis'].value_counts().to_dict()}")

    fold_reports: list[EvalReport] = []
    for fold in cfg.folds:
        print(f"\n=== fold {fold} ===")
        rep = train_fold(cfg, df, fold)
        fold_reports.append(rep)

    if len(fold_reports) > 1:
        mean_qwk = float(np.mean([r.qwk for r in fold_reports]))
        mean_f1 = float(np.mean([r.macro_f1 for r in fold_reports]))
        print(
            f"\nCV mean over {len(fold_reports)} folds: "
            f"QWK={mean_qwk:.4f}  macroF1={mean_f1:.4f}"
        )


if __name__ == "__main__":
    main()
