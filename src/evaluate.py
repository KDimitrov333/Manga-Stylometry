"""Comprehensive v2 evaluation: Macro-F1, ECE, page-level voting, blur ablation, Grad-CAM, and Duranki probe."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from safetensors.torch import load_file
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from model import MangaCNN, MangaResNet, build_model
from splits import collect_series_indices, get_page_key


def load_model(checkpoint_path, num_classes, model_type, device):
    """Load either legacy .pth or safe .safetensors checkpoints."""
    ckpt_str = str(checkpoint_path)
    if ckpt_str.endswith(".safetensors"):
        clean_state = load_file(ckpt_str, device=str(device))
    else:
        state = torch.load(ckpt_str, map_location=device, weights_only=True)
        clean_state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}

    if model_type == "resnet":
        model = MangaResNet(num_classes=num_classes).to(device)
    elif model_type == "cnn":
        model = MangaCNN(num_classes=num_classes).to(device)
    else:
        model = build_model(model_type, num_classes=num_classes, pretrained=False).to(device)
    model.load_state_dict(clean_state)
    model.eval()
    return model


def compute_class_metrics(matrix):
    """Return per-class (precision, recall) percentages with zero-division guards."""
    num_classes = len(matrix)
    metrics = []
    for i in range(num_classes):
        tp = float(matrix[i][i])
        row_sum = float(sum(matrix[i]))
        col_sum = float(sum(matrix[r][i] for r in range(num_classes)))
        recall = 100.0 * tp / row_sum if row_sum > 0 else 0.0
        precision = 100.0 * tp / col_sum if col_sum > 0 else 0.0
        metrics.append((precision, recall))
    return metrics


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) in percentage points."""
    if isinstance(n_bins, bool) or n_bins <= 0:
        raise ValueError(f"n_bins must be a positive integer, got {n_bins}")
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    if probs.ndim != 2:
        raise ValueError(f"probs must be 2D (N, C), got shape {probs.shape}")
    if probs.shape[1] == 0:
        raise ValueError("probs must have at least one class column")
    if labels.ndim != 1 or probs.shape[0] != len(labels):
        raise ValueError(f"probs rows ({probs.shape[0]}) must match 1D labels length ({labels.shape})")
    if len(labels) == 0:
        return 0.0
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == labels).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confidences >= lo) & (confidences <= hi) if i == 0 else (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(labels)) * abs(float(correct[mask].mean()) - float(confidences[mask].mean()))
    return round(100.0 * ece, 3)


def aggregate_page_predictions(
    filepaths: list[str],
    probs: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float | int]:
    """Aggregate patch predictions to full-page authorship via mean-prob & majority vote."""
    page_probs: dict[str, list[np.ndarray]] = defaultdict(list)
    page_preds: dict[str, list[int]] = defaultdict(list)
    page_label: dict[str, int] = {}

    for fp, pr, lbl in zip(filepaths, probs, labels, strict=True):
        pk = get_page_key(fp)
        lbl_int = int(lbl)
        if pk in page_label and page_label[pk] != lbl_int:
            raise ValueError(f"Conflicting labels for page {pk!r}: {page_label[pk]} vs {lbl_int}")
        page_probs[pk].append(pr)
        page_preds[pk].append(int(np.argmax(pr)))
        page_label[pk] = lbl_int

    y_true, y_mean, y_vote = [], [], []
    for pk, lbl in page_label.items():
        y_true.append(lbl)
        mean_p = np.mean(page_probs[pk], axis=0)
        y_mean.append(int(np.argmax(mean_p)))
        counts = Counter(page_preds[pk])
        y_vote.append(min(counts, key=lambda cls: (-counts[cls], cls)))

    n_pages = len(y_true)
    if n_pages == 0:
        return {"pages": 0, "mean_prob_acc": 0.0, "mean_prob_macro_f1": 0.0, "majority_acc": 0.0, "majority_macro_f1": 0.0}
    return {
        "pages": n_pages,
        "mean_prob_acc": round(100.0 * sum(int(a == b) for a, b in zip(y_mean, y_true, strict=True)) / n_pages, 2),
        "mean_prob_macro_f1": round(100.0 * float(f1_score(y_true, y_mean, average="macro", zero_division=0)), 2),
        "majority_acc": round(100.0 * sum(int(a == b) for a, b in zip(y_vote, y_true, strict=True)) / n_pages, 2),
        "majority_macro_f1": round(100.0 * float(f1_score(y_true, y_vote, average="macro", zero_division=0)), 2),
    }


class GaussianBlur:
    def __init__(self, sigma: float) -> None:
        if not math.isfinite(sigma) or sigma < 0:
            raise ValueError(f"sigma must be finite and non-negative, got {sigma}")
        self.sigma = sigma

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.sigma == 0:
            return img
        img_np = np.array(img)
        ksize = int(self.sigma * 6) | 1
        blurred = cv2.GaussianBlur(img_np, (ksize, ksize), self.sigma)
        return Image.fromarray(blurred)


def compute_gradcam_overlay(model: torch.nn.Module, input_tensor: torch.Tensor, target_class: int) -> np.ndarray:
    """Compute a normalized [0, 1] Grad-CAM heatmap for a single (1, 1, H, W) tensor."""
    target_layer = model.gradcam_target_layer()
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_mod, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_mod, _gin, gout):
        gradients.append(gout[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        inp = input_tensor.clone().detach().requires_grad_(True)
        logits = model(inp)
        score = logits[0, target_class]
        score.backward()
        act = activations[0][0]  # (C, H', W')
        grad = gradients[0][0]   # (C, H', W')
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * act).sum(dim=0))
        cam_np = cam.cpu().numpy()
        cam_np = cv2.resize(cam_np, (input_tensor.shape[-1], input_tensor.shape[-2]))
        cam_max = float(cam_np.max())
        if cam_max > 1e-8:
            cam_np = cam_np / cam_max
        return cam_np
    finally:
        h1.remove()
        h2.remove()


def save_confusion_matrix(matrix: np.ndarray, classes: list[str], out_path: Path, title: str) -> None:
    n = len(classes)
    fig, ax = plt.subplots(figsize=(max(7, n * 1.4), max(5.5, n * 1.1)))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([c.replace("_", " ") for c in classes], rotation=35, ha="right")
    ax.set_yticklabels([c.replace("_", " ") for c in classes])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    thresh = matrix.max() / 2.0 if matrix.size else 0.0
    for i in range(n):
        for j in range(n):
            color = "white" if matrix[i, j] > thresh else "black"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color, fontsize=9)
    plt.colorbar(ax.images[0])
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_gradcam_grid(
    model: torch.nn.Module,
    dataset,
    test_indices: list[int],
    classes: list[str],
    device: torch.device,
    out_path: Path,
) -> None:
    """Save 2xN grid of raw grayscale patches and Grad-CAM overlays (1 per artist)."""
    chosen: list[tuple[int, int]] = []
    seen: set[int] = set()
    for idx in test_indices:
        lbl = dataset.targets[idx]
        if lbl not in seen:
            chosen.append((idx, lbl))
            seen.add(lbl)
        if len(chosen) == len(classes):
            break
    if not chosen:
        return
    chosen.sort(key=lambda t: t[1])
    n = len(chosen)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6.2))
    if n == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for col, (idx, lbl) in enumerate(chosen):
        tensor, _ = dataset[idx]
        cam = compute_gradcam_overlay(model, tensor.unsqueeze(0).to(device), target_class=lbl)
        img_gray = ((tensor[0].numpy() * 0.5) + 0.5).clip(0.0, 1.0)
        axes[0, col].imshow(img_gray, cmap="gray")
        axes[0, col].set_title(classes[lbl].replace("_", " "), fontsize=10)
        axes[0, col].axis("off")

        axes[1, col].imshow(img_gray, cmap="gray")
        axes[1, col].imshow(cam, cmap="jet", alpha=0.42, vmin=0.0, vmax=1.0)
        axes[1, col].set_title("Grad-CAM", fontsize=9)
        axes[1, col].axis("off")

    fig.suptitle("Grad-CAM Spatial Attribution on Unseen Test Patches", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_ablation_curve(
    model: torch.nn.Module,
    data_root: str,
    test_indices: list[int],
    classes: list[str],
    device: torch.device,
    sigmas: list[int] | None = None,
) -> dict[str, float]:
    if sigmas is None:
        sigmas = [0, 1, 2, 3, 5, 7, 10, 15]
    results: dict[str, float] = {}
    for sigma in sigmas:
        tf = transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=1),
                GaussianBlur(sigma),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5]),
            ]
        )
        ds = torchvision.datasets.ImageFolder(root=data_root, transform=tf)
        sub = Subset(ds, test_indices)
        loader = DataLoader(sub, batch_size=32, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in loader:
                inputs, labels = inputs.to(device), labels.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits = model(inputs)
                preds = logits.argmax(dim=1)
                total += labels.size(0)
                correct += int(preds.eq(labels).sum().item())
        results[str(sigma)] = round(100.0 * correct / max(total, 1), 2)
    return results


def infer_subset(
    model: torch.nn.Module,
    dataset,
    indices: list[int],
    device: torch.device,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if not indices:
        classes = getattr(dataset, "classes", None)
        if classes is not None:
            num_classes = len(classes)
        else:
            class_to_idx = getattr(dataset, "class_to_idx", None)
            num_classes = len(class_to_idx) if class_to_idx is not None else 0
        return np.empty((0, num_classes), dtype=np.float32), np.empty((0,), dtype=np.int64), []
    use_nhwc = device.type == "cuda"
    if use_nhwc:
        model = model.to(memory_format=torch.channels_last)
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=use_nhwc)
    all_probs: list[np.ndarray] = []
    all_labels: list[int] = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            if use_nhwc:
                inputs = inputs.to(memory_format=torch.channels_last)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_nhwc):
                logits = model(inputs)
            probs = F.softmax(logits.float(), dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.extend(labels.tolist())
    filepaths = [dataset.samples[i][0] for i in indices]
    return np.concatenate(all_probs, axis=0), np.array(all_labels, dtype=np.int64), filepaths


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Manga-Stylometry v2 Checkpoint")
    parser.add_argument("--model", type=str, required=True, choices=["cnn", "resnet", "multiscale", "fft_cnn", "resnet18"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="chapter", choices=["chapter", "series"])
    parser.add_argument("--data-dir", type=str, default="data/processed_v2")
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--with-ablation", action="store_true")
    parser.add_argument("--with-gradcam", action="store_true")
    parser.add_argument("--with-duranki-probe", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    project_root = Path(__file__).resolve().parent.parent
    data_root = str(project_root / args.data_dir)
    splits_path = project_root / "data" / f"splits_v2_{args.split}.json"

    eval_tf = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )
    dataset = torchvision.datasets.ImageFolder(root=data_root, transform=eval_tf)
    classes = dataset.classes
    with open(splits_path) as f:
        sp = json.load(f)
    test_indices = sp["test"]

    model = load_model(args.checkpoint, num_classes=len(classes), model_type=args.model, device=device)
    tag = args.tag or f"{args.model}_{args.split}"
    results_dir = project_root / "results"
    results_dir.mkdir(exist_ok=True)
    assets_dir = project_root / "docs" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    probs, labels, filepaths = infer_subset(model, dataset, test_indices, device)
    if len(labels) == 0:
        preds = np.empty((0,), dtype=np.int64)
        patch_acc = 0.0
        patch_f1 = 0.0
    else:
        preds = probs.argmax(axis=1)
        patch_acc = round(100.0 * float((preds == labels).mean()), 2)
        patch_f1 = round(100.0 * float(f1_score(labels, preds, average="macro", zero_division=0)), 2)
    ece = compute_ece(probs, labels, n_bins=15)
    page_metrics = aggregate_page_predictions(filepaths, probs, labels)

    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(labels, preds):
        matrix[int(t), int(p)] += 1
    cls_metrics = {}
    for i, (prec, rec) in enumerate(compute_class_metrics(matrix)):
        cls_metrics[classes[i]] = {"precision": round(prec, 2), "recall": round(rec, 2)}

    cm_path = results_dir / f"cm_{tag}.png"
    save_confusion_matrix(matrix, classes, cm_path, title=f"Confusion Matrix — {tag} (Patch F1={patch_f1:.1f}%)")

    payload: dict = {
        "tag": tag,
        "model": args.model,
        "split": args.split,
        "classes": classes,
        "test_patches": len(test_indices),
        "patch_acc": patch_acc,
        "patch_macro_f1": patch_f1,
        "ece_pct": ece,
        "page_level": page_metrics,
        "per_class": cls_metrics,
        "confusion_matrix": matrix.tolist(),
    }

    if args.with_ablation:
        ablation = run_ablation_curve(model, data_root, test_indices, classes, device)
        payload["blur_ablation"] = ablation

    if args.with_gradcam:
        save_gradcam_grid(model, dataset, test_indices, classes, device, assets_dir / f"gradcam_{tag}.png")

    if args.with_duranki_probe and "Kentaro_Miura" in classes:
        miura_idx = classes.index("Kentaro_Miura")
        duranki_indices = collect_series_indices(dataset, "Kentaro_Miura", "Duranki")
        berserk_test_indices = [i for i in test_indices if dataset.targets[i] == miura_idx]
        if duranki_indices and berserk_test_indices:
            d_probs, _, _ = infer_subset(model, dataset, duranki_indices, device)
            b_probs, _, _ = infer_subset(model, dataset, berserk_test_indices, device)
            d_preds = d_probs.argmax(axis=1)
            b_preds = b_probs.argmax(axis=1)
            d_entropy = float((-np.sum(d_probs * np.log(np.clip(d_probs, 1e-8, 1.0)), axis=1)).mean())
            b_entropy = float((-np.sum(b_probs * np.log(np.clip(b_probs, 1e-8, 1.0)), axis=1)).mean())
            d_dist = {classes[i]: round(100.0 * float((d_preds == i).mean()), 2) for i in range(len(classes))}
            payload_probe = {
                "tag": tag,
                "duranki_patches": len(duranki_indices),
                "solo_miura_test_patches": len(berserk_test_indices),
                "duranki_miura_rate_pct": round(100.0 * float((d_preds == miura_idx).mean()), 2),
                "solo_miura_rate_pct": round(100.0 * float((b_preds == miura_idx).mean()), 2),
                "duranki_mean_p_miura": round(100.0 * float(d_probs[:, miura_idx].mean()), 2),
                "solo_mean_p_miura": round(100.0 * float(b_probs[:, miura_idx].mean()), 2),
                "duranki_mean_entropy": round(d_entropy, 4),
                "solo_mean_entropy": round(b_entropy, 4),
                "duranki_prediction_dist": d_dist,
            }
            with open(results_dir / f"duranki_probe_{tag}.json", "w") as f:
                json.dump(payload_probe, f, indent=2)
            print(f"Duranki Probe ({tag}): {payload_probe}", flush=True)

    out_json = results_dir / f"eval_{tag}.json"
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(
        f"[EVAL {tag}] patch_acc={patch_acc:.2f}% macro_f1={patch_f1:.2f}% ece={ece:.2f}% | "
        f"page_acc={page_metrics['mean_prob_acc']:.2f}% page_f1={page_metrics['mean_prob_macro_f1']:.2f}% ({page_metrics['pages']} pp)",
        flush=True,
    )


if __name__ == "__main__":
    main()
