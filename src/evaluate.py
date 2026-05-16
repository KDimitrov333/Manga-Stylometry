import os
import sys
import json
import argparse

import numpy as np
import cv2
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from model import MangaCNN, MangaResNet


def load_model(checkpoint_path, num_classes, model_type, device):
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    # Strip torch.compile prefix from state dict keys
    clean_state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}

    if model_type == "resnet":
        model = MangaResNet(num_classes=num_classes).to(device)
    else:
        model = MangaCNN(num_classes=num_classes).to(device)
    
    model.load_state_dict(clean_state)
    model.eval()
    return model


def run_confusion_matrix(model, test_loader, classes, device, results_dir):
    num_classes = len(classes)
    matrix = np.zeros((num_classes, num_classes), dtype=int)

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            for t, p in zip(labels, predicted):
                matrix[t.item()][p.item()] += 1

    # Print
    print("Confusion Matrix:")
    header = "".ljust(14) + "".join(c[:10].ljust(12) for c in classes)
    print(header)
    for i, row in enumerate(matrix):
        print(classes[i][:12].ljust(14) + "".join(str(v).ljust(12) for v in row))

    for i in range(num_classes):
        tp = matrix[i][i]
        recall = 100.0 * tp / matrix[i].sum()
        precision = 100.0 * tp / matrix[:, i].sum()
        print(f"  {classes[i]}: Precision={precision:.1f}%, Recall={recall:.1f}%")

    # Save plot
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (Test Set)")

    for i in range(num_classes):
        for j in range(num_classes):
            color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color)

    plt.colorbar(ax.images[0])
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "confusion_matrix.png"), dpi=150)
    plt.close()
    print(f"Saved: {results_dir}/confusion_matrix.png\n")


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


def run_ablation(model, dataset, test_indices, classes, device, results_dir):
    print("Low-Pass Filter Ablation:")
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
        blur_loader = DataLoader(blur_subset, batch_size=32, shuffle=False, num_workers=4)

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

    # Save JSON
    with open(os.path.join(results_dir, "ablation.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sigmas, [results[s] for s in sigmas], "o-", linewidth=2, markersize=8)
    ax.set_xlabel("Gaussian Blur Sigma")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Accuracy vs. Low-Pass Filter Strength")
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=100.0 / len(classes), color="r", linestyle="--", label="Random chance")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "ablation.png"), dpi=150)
    plt.close()
    print(f"Saved: {results_dir}/ablation.json, {results_dir}/ablation.png\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Manga Stylometry Model")
    parser.add_argument("--model", type=str, default="cnn", choices=["cnn", "resnet"], help="Model architecture")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    processed_dir = os.path.join(project_root, "data", "processed")
    splits_path = os.path.join(project_root, "data", "splits.json")
    
    checkpoint_filename = "best_manga_cnn.pth" if args.model == "cnn" else "best_manga_resnet.pth"
    checkpoint_path = os.path.join(project_root, "checkpoints", checkpoint_filename)
    
    results_dir = os.path.join(project_root, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Dataset and splits
    val_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    dataset = torchvision.datasets.ImageFolder(root=processed_dir, transform=val_transform)
    classes = dataset.classes
    num_classes = len(classes)

    with open(splits_path, "r") as f:
        split_data = json.load(f)
    test_indices = split_data["test"]

    test_subset = Subset(dataset, test_indices)
    test_loader = DataLoader(test_subset, batch_size=32, shuffle=False, num_workers=4)

    print(f"Evaluating {args.model.upper()} on {device}, {len(test_indices)} test samples\n")

    model = load_model(checkpoint_path, num_classes, args.model, device)
    run_confusion_matrix(model, test_loader, classes, device, results_dir)
    run_ablation(model, dataset, test_indices, classes, device, results_dir)


if __name__ == "__main__":
    main()
