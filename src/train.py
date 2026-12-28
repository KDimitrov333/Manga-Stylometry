"""Unified v2 trainer for Manga-Stylometry (chapter/cross-series splits, Macro-F1, .safetensors)."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
import yaml
from PIL import ImageFile
from safetensors.torch import save_file
from sklearn.metrics import f1_score
from torch import nn, optim
from torch.utils.data import DataLoader, Subset, TensorDataset, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(__file__))
from augmentations import build_eval_transform, build_train_transform
from model import build_model
from splits import (
    build_chapter_splits,
    build_cross_series_splits,
    save_splits,
)
from splits import (
    get_chapter_key as _get_chapter_key,
)

cv2.setNumThreads(0)
ImageFile.LOAD_TRUNCATED_IMAGES = True


# Backwards-compatible helpers for existing unit tests
def get_chapter_key(filepath):
    filename = os.path.splitext(os.path.basename(filepath))[0]
    parts = filename.rsplit("_", 3)
    return parts[0] if len(parts) >= 2 else _get_chapter_key(filepath)


def generate_splits(dataset, splits_path, seed=42):
    splits = build_chapter_splits(dataset, seed=seed)
    save_splits(splits, splits_path, meta={"seed": seed, "mode": "chapter"})
    print(f"Split saved: Train={len(splits['train'])}, Val={len(splits['val'])}, Test={len(splits['test'])}")
    return splits["train"], splits["val"], splits["test"]


def load_yaml_config(config_path: Path) -> dict:
    if not config_path.exists():
        return {}
    with open(config_path) as f:
        parsed = yaml.safe_load(f)
    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}, got {type(parsed).__name__}")
    return parsed


def run_smoke_test(model_name: str, device: torch.device) -> None:
    t0 = time.time()
    torch.manual_seed(0)
    num_classes = 4
    model = build_model(model_name, num_classes=num_classes, pretrained=False).to(device)
    x = torch.randn(4, 1, 512, 512)
    y = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    opt = optim.AdamW(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()

    model.train()
    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        opt.zero_grad()
        out = model(bx)
        loss = crit(out, by)
        loss.backward()
        opt.step()

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / f"smoke_{model_name}.safetensors"
        state = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
        save_file(state, str(ckpt), metadata={"model": model_name, "num_classes": str(num_classes)})
        size_mb = ckpt.stat().st_size / (1024 * 1024)

    params = sum(p.numel() for p in model.parameters())
    print(f"SMOKE TEST PASSED | model={model_name} | params={params:,} | safetensors={size_mb:.2f} MB | {time.time() - t0:.2f}s")


def _build_sampler(labels: list[int], num_samples: int | None = None) -> WeightedRandomSampler | None:
    if num_samples is not None and num_samples <= 0:
        raise ValueError(f"num_samples must be > 0, got {num_samples}")
    if not labels:
        return None
    counts = Counter(labels)
    weights = [1.0 / counts[lbl] for lbl in labels]
    n = num_samples if num_samples is not None else len(weights)
    return WeightedRandomSampler(weights, num_samples=n, replacement=True)


def resolve_train_hyperparams(args: argparse.Namespace, tr_cfg: dict) -> dict[str, int | float]:
    batch_size = int(args.batch_size) if args.batch_size is not None else int(tr_cfg.get("batch_size", 32))
    epochs = int(args.epochs) if args.epochs is not None else int(tr_cfg.get("epochs", 15))
    patience = int(args.patience) if args.patience is not None else int(tr_cfg.get("patience", 4))
    lr = float(args.lr) if args.lr is not None else float(tr_cfg.get("lr", 1e-3))
    seed = int(args.seed) if args.seed is not None else int(tr_cfg.get("seed", 42))
    raw_samples = getattr(args, "samples_per_epoch", 0)
    samples_per_epoch = int(raw_samples) if raw_samples is not None else 0

    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if epochs <= 0:
        raise ValueError(f"epochs must be > 0, got {epochs}")
    if patience < 0:
        raise ValueError(f"patience must be >= 0, got {patience}")
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f"lr must be finite and > 0, got {lr}")
    if samples_per_epoch < 0:
        raise ValueError(f"samples_per_epoch must be >= 0, got {samples_per_epoch}")

    return {
        "batch_size": batch_size,
        "epochs": epochs,
        "patience": patience,
        "lr": lr,
        "seed": seed,
        "samples_per_epoch": samples_per_epoch,
    }


def _save_safetensors(model: nn.Module, path: Path, metadata: dict[str, str]) -> None:
    raw_model = getattr(model, "_orig_mod", model)
    state = {k: v.detach().contiguous().cpu() for k, v in raw_model.state_dict().items()}
    save_file(state, str(path), metadata=metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Manga-Stylometry v2 Model")
    parser.add_argument(
        "--model",
        type=str,
        default="fft_cnn",
        choices=["cnn", "resnet", "multiscale", "fft_cnn", "resnet18"],
    )
    parser.add_argument("--split", type=str, default="chapter", choices=["chapter", "series"])
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-scan-aug", action="store_true", help="Disable JPEG/gamma/scale scan-invariant augmentations")
    parser.add_argument("--samples-per-epoch", type=int, default=0, help="Optional balanced sample cap per epoch (0 = full)")
    parser.add_argument("--run-tag", type=str, default=None, help="Optional suffix for checkpoint/metrics files")
    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet pretrained weights for resnet18")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast synthetic 1-epoch smoke test (<3s)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke_test:
        run_smoke_test(args.model, device)
        return

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_yaml_config(project_root / args.config)
    data_cfg = cfg.get("data", {})
    tr_cfg = cfg.get("train", {})
    aug_cfg = cfg.get("augmentations", {})
    sp_cfg = cfg.get("splits", {})

    processed_dir = str(project_root / (args.data_dir or data_cfg.get("processed_dir", "data/processed_v2")))
    hp = resolve_train_hyperparams(args, tr_cfg)
    batch_size = int(hp["batch_size"])
    epochs = int(hp["epochs"])
    patience = int(hp["patience"])
    lr = float(hp["lr"])
    weight_decay = float(tr_cfg.get("weight_decay", 1e-2))
    label_smoothing = float(tr_cfg.get("label_smoothing", 0.05))
    num_workers = int(tr_cfg.get("num_workers", 6))
    seed = int(hp["seed"])
    samples_per_epoch = int(hp["samples_per_epoch"])
    use_scan_aug = not args.no_scan_aug

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_tf = build_train_transform(
        use_scan_aug=use_scan_aug,
        patch_size=int(data_cfg.get("patch_size", 512)),
        jpeg_p=float(aug_cfg.get("jpeg_p", 0.7)),
        jpeg_min_q=int(aug_cfg.get("jpeg_min_q", 65)),
        jpeg_max_q=int(aug_cfg.get("jpeg_max_q", 95)),
    )
    eval_tf = build_eval_transform()

    full_train_ds = torchvision.datasets.ImageFolder(root=processed_dir, transform=train_tf)
    full_eval_ds = torchvision.datasets.ImageFolder(root=processed_dir, transform=eval_tf)
    classes = full_train_ds.classes
    num_classes = len(classes)

    exclude_series = set(sp_cfg.get("exclude_from_train", ["Duranki"]))
    splits_dir = project_root / "data"
    splits_path = str(splits_dir / f"splits_v2_{args.split}.json")

    if os.path.exists(splits_path):
        with open(splits_path) as f:
            sp_data = json.load(f)
        # Rebuild if classes changed (e.g. after dataset expansion)
        if sp_data.get("classes") == classes and sp_data.get("total_samples") == len(full_train_ds):
            splits = {"train": sp_data["train"], "val": sp_data["val"], "test": sp_data["test"]}
        else:
            splits = None
    else:
        splits = None

    if splits is None:
        if args.split == "series":
            holdout_map = sp_cfg.get("cross_series_holdout", {})
            splits = build_cross_series_splits(
                full_train_ds, holdout_map=holdout_map, seed=seed, exclude_series=exclude_series
            )
        else:
            splits = build_chapter_splits(full_train_ds, seed=seed, exclude_series=exclude_series)
        save_splits(
            splits,
            splits_path,
            meta={
                "seed": seed,
                "mode": args.split,
                "classes": classes,
                "total_samples": len(full_train_ds),
                "excluded_series": sorted(exclude_series),
            },
        )

    print(
        f"Dataset: {processed_dir} | Classes ({num_classes}): {classes}\n"
        f"Split ({args.split}): train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}\n"
        f"Scan-Invariant Aug: {use_scan_aug} | Device: {device} | Epochs: {epochs} | Batch: {batch_size}",
        flush=True,
    )

    train_subset = Subset(full_train_ds, splits["train"])
    val_subset = Subset(full_eval_ds, splits["val"])
    train_labels = [full_train_ds.targets[i] for i in splits["train"]]
    sampler = _build_sampler(train_labels, num_samples=samples_per_epoch or None)

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=(num_workers > 0),
    )

    use_nhwc = device.type == "cuda"
    if use_nhwc:
        torch.backends.cudnn.benchmark = True
    model = build_model(args.model, num_classes=num_classes, pretrained=args.pretrained).to(device)
    if use_nhwc:
        model = model.to(memory_format=torch.channels_last)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model} | Parameters: {total_params:,}", flush=True)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    use_amp = device.type == "cuda" and bool(tr_cfg.get("bf16", True)) and torch.cuda.is_bf16_supported()

    tag = args.run_tag or f"{args.model}_{args.split}{'' if use_scan_aug else '_noaug'}"
    ckpt_dir = project_root / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / f"best_{tag}.safetensors"

    results_dir = project_root / "results"
    results_dir.mkdir(exist_ok=True)

    best_val_f1 = -1.0
    best_epoch = 0
    patience_counter = 0
    history = []
    t_start = time.time()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_correct = 0
        tr_total = 0
        tr_loss_sum = 0.0
        tr_non_finite = False

        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            if use_nhwc:
                inputs = inputs.to(memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(inputs)
                    loss = criterion(logits, labels)
            else:
                logits = model(inputs)
                loss = criterion(logits, labels)
            if not bool(torch.isfinite(loss).all()) or not bool(torch.isfinite(logits).all()):
                tr_non_finite = True
                print(
                    f"Non-finite training logits/loss ({loss.item()}) at epoch {epoch}; "
                    "aborting training without saving.",
                    flush=True,
                )
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            tr_loss_sum += float(loss.item()) * labels.size(0)
            preds = logits.argmax(dim=1)
            tr_total += labels.size(0)
            tr_correct += int(preds.eq(labels).sum().item())

        if tr_non_finite:
            break

        scheduler.step()
        tr_acc = 100.0 * tr_correct / max(tr_total, 1)
        tr_loss = tr_loss_sum / max(tr_total, 1)

        # Validation
        model.eval()
        val_loss_sum = 0.0
        val_non_finite = False
        val_preds_all: list[int] = []
        val_labels_all: list[int] = []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                if use_nhwc:
                    inputs = inputs.to(memory_format=torch.channels_last)
                labels = labels.to(device, non_blocking=True)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(inputs)
                        loss = criterion(logits, labels)
                else:
                    logits = model(inputs)
                    loss = criterion(logits, labels)
                if not bool(torch.isfinite(loss).all()) or not bool(torch.isfinite(logits).all()):
                    val_non_finite = True
                    val_loss_sum = float("nan")
                    break
                val_loss_sum += float(loss.item()) * labels.size(0)
                val_preds_all.extend(logits.argmax(dim=1).cpu().tolist())
                val_labels_all.extend(labels.cpu().tolist())

        has_val = len(val_labels_all) > 0
        if val_non_finite:
            val_loss = float("nan")
            val_acc = 0.0
            val_f1 = 0.0
        elif not has_val:
            val_loss = float("inf")
            val_acc = 0.0
            val_f1 = 0.0
        else:
            val_loss = val_loss_sum / len(val_labels_all)
            val_acc = 100.0 * sum(int(p == y) for p, y in zip(val_preds_all, val_labels_all)) / len(val_labels_all)
            val_f1 = 100.0 * float(f1_score(val_labels_all, val_preds_all, average="macro", zero_division=0))
        val_valid = has_val and not val_non_finite and math.isfinite(val_loss) and math.isfinite(val_f1)
        ep_sec = time.time() - ep_t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 4) if math.isfinite(tr_loss) else None,
                "train_acc": round(tr_acc, 2),
                "val_loss": round(val_loss, 4) if math.isfinite(val_loss) else None,
                "val_acc": round(val_acc, 2),
                "val_macro_f1": round(val_f1, 2),
                "seconds": round(ep_sec, 2),
            }
        )
        print(
            f"Epoch {epoch:02d}/{epochs} ({ep_sec:.1f}s) | tr_loss={tr_loss:.4f} tr_acc={tr_acc:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.2f}% val_macro_f1={val_f1:.2f}%",
            flush=True,
        )

        if val_valid and val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            _save_safetensors(
                model,
                ckpt_path,
                metadata={
                    "model": args.model,
                    "split": args.split,
                    "scan_aug": str(use_scan_aug),
                    "classes": json.dumps(classes),
                    "best_epoch": str(best_epoch),
                    "best_val_macro_f1": f"{best_val_f1:.2f}",
                },
            )
            print(f"  -> Saved {ckpt_path.name} (val_macro_f1={best_val_f1:.2f}%)", flush=True)
        else:
            if not val_valid:
                print(
                    f"  -> Skipping checkpoint save at epoch {epoch} "
                    f"(val_samples={len(val_labels_all)}, non_finite={val_non_finite}, val_loss={val_loss})",
                    flush=True,
                )
            patience_counter += 1
            if patience_counter >= patience:
                best_desc = f"val_macro_f1={best_val_f1:.2f}%" if best_epoch > 0 else "no valid checkpoint saved"
                print(f"Early stopping at epoch {epoch} (best={best_epoch}, {best_desc})", flush=True)
                break

    total_min = (time.time() - t_start) / 60.0
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    )

    summary = {
        "tag": tag,
        "model": args.model,
        "split": args.split,
        "scan_aug": use_scan_aug,
        "classes": classes,
        "num_params": total_params,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 2) if best_epoch > 0 else None,
        "train_minutes": round(total_min, 2),
        "peak_vram_mb": peak_vram_mb,
        "checkpoint": str(ckpt_path.relative_to(project_root)) if best_epoch > 0 else None,
        "history": history,
    }
    meta_path = results_dir / f"train_{tag}.json"
    with open(meta_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"DONE {tag} in {total_min:.2f}m | peak_vram={peak_vram_mb} MB | saved {meta_path.name}", flush=True)


if __name__ == "__main__":
    main()
