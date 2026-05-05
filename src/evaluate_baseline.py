import os
import sys
import json

import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18
from torch.utils.data import DataLoader, Subset
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_model(checkpoint_path, num_classes, device):
    model = resnet18()
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(512, num_classes)

    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model


def run_confusion_matrix(model, test_loader, classes, device, results_dir):
    print("=" * 60)
    print("CONFUSION MATRIX (ResNet-18)")
    print("=" * 60 + "\n")

    num_classes = len(classes)
    matrix = np.zeros((num_classes, num_classes), dtype=int)

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)

            for t, p in zip(labels, predicted):
                matrix[t.item()][p.item()] += 1

    # Print matrix
    header = "True \\ Pred".ljust(16) + "".join(c[:10].ljust(12) for c in classes)
    print(header)
    print("-" * len(header))
    for i, row in enumerate(matrix):
        line = classes[i][:14].ljust(16) + "".join(str(v).ljust(12) for v in row)
        print(line)
    print()

    # Per-class precision and recall
    print("Per-class metrics:")
    for i in range(num_classes):
        tp = matrix[i][i]
        row_sum = matrix[i].sum()
        col_sum = matrix[:, i].sum()
        recall = 100.0 * tp / row_sum if row_sum > 0 else 0
        precision = 100.0 * tp / col_sum if col_sum > 0 else 0
        print(f"  {classes[i]}: Precision={precision:.1f}%, Recall={recall:.1f}%")
    print()

    # Save heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, cmap="Blues")

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix - ResNet-18 (Test Set)")

    for i in range(num_classes):
        for j in range(num_classes):
            color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color)

    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "confusion_matrix_resnet18.png"), dpi=150)
    plt.close()
    print(f"  Saved to {results_dir}/confusion_matrix_resnet18.png\n")


class GaussianBlur:
    def __init__(self, sigma):
        self.sigma = sigma

    def __call__(self, img):
        if self.sigma == 0:
            return img
        img_np = np.array(img)
        ksize = int(self.sigma * 6) | 1
        blurred = cv2.GaussianBlur(img_np, (ksize, ksize), self.sigma)
        return Image.fromarray(blurred)


def run_ablation(model, dataset, test_indices, classes, device, results_dir, batch_size=32, num_workers=4):
    print("=" * 60)
    print("LOW-PASS FILTER ABLATION (ResNet-18)")
    print("=" * 60 + "\n")

    sigmas = [0, 1, 2, 3, 5, 7, 10, 15]
    results = {}

    for sigma in sigmas:
        blur_transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            GaussianBlur(sigma),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        blur_dataset = torchvision.datasets.ImageFolder(root=dataset.root, transform=blur_transform)
        blur_subset = Subset(blur_dataset, test_indices)
        blur_loader = DataLoader(blur_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, labels in blur_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        acc = 100.0 * correct / total
        results[sigma] = acc
        print(f"  sigma={sigma:>2d}  accuracy={acc:.2f}%")

    print()

    # Save JSON
    ablation_path = os.path.join(results_dir, "ablation_resnet18.json")
    with open(ablation_path, "w") as f:
        json.dump(results, f, indent=2)

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sigmas, [results[s] for s in sigmas], "o-", linewidth=2, markersize=8)
    ax.set_xlabel("Gaussian Blur Sigma")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Accuracy vs. Low-Pass Filter Strength (ResNet-18)")
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=100.0 / len(classes), color="r", linestyle="--", label="Random chance")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "ablation_resnet18.png"), dpi=150)
    plt.close()
    print(f"  Saved to {results_dir}/ablation_resnet18.json and {results_dir}/ablation_resnet18.png\n")

    return results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Paths
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    processed_dir = os.path.join(project_root, "data", "processed")
    splits_path = os.path.join(project_root, "data", "splits.json")
    checkpoint_path = os.path.join(project_root, "checkpoints", "best_resnet18.pth")
    results_dir = os.path.join(project_root, "results")

    os.makedirs(results_dir, exist_ok=True)

    print(f"Evaluation (ResNet-18) on {device}\n")

    # Dataset
    val_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    dataset = torchvision.datasets.ImageFolder(root=processed_dir, transform=val_transform)
    classes = dataset.classes
    num_classes = len(classes)

    # Load splits
    with open(splits_path, "r") as f:
        split_data = json.load(f)
    test_indices = split_data["test"]

    test_subset = Subset(dataset, test_indices)
    test_loader = DataLoader(test_subset, batch_size=32, shuffle=False, num_workers=4)

    print(f"  Classes: {classes}")
    print(f"  Test samples: {len(test_indices)}\n")

    # Model
    model = load_model(checkpoint_path, num_classes, device)
    print(f"  Loaded checkpoint: {checkpoint_path}\n")

    # Run evaluations
    run_confusion_matrix(model, test_loader, classes, device, results_dir)
    run_ablation(model, dataset, test_indices, classes, device, results_dir)

    print("=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
