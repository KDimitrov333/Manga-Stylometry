import os
import sys
import json

import numpy as np
import cv2
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from model import MangaCNN


def load_model(checkpoint_path, num_classes, device):
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    clean_state = {}
    for key, value in state.items():
        clean_key = key.replace("_orig_mod.", "")
        clean_state[clean_key] = value

    model = MangaCNN(num_classes=num_classes).to(device)
    model.load_state_dict(clean_state)
    model.eval()
    return model


def run_confusion_matrix(model, test_loader, classes, device, results_dir):
    print("=" * 60)
    print("CONFUSION MATRIX")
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
    ax.set_title("Confusion Matrix (Test Set)")

    for i in range(num_classes):
        for j in range(num_classes):
            color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color)

    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "confusion_matrix.png"), dpi=150)
    plt.close()
    print(f"  Saved to {results_dir}/confusion_matrix.png\n")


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
    print("LOW-PASS FILTER ABLATION")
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
    ablation_path = os.path.join(results_dir, "ablation.json")
    with open(ablation_path, "w") as f:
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
    print(f"  Saved to {results_dir}/ablation.json and {results_dir}/ablation.png\n")

    return results



def run_occlusion(model, dataset, test_indices, classes, device, results_dir,
                  patch_size=64, stride=32, num_samples=4):
    print("=" * 60)
    print("OCCLUSION SENSITIVITY")
    print("=" * 60 + "\n")

    occ_dir = os.path.join(results_dir, "occlusion")
    os.makedirs(occ_dir, exist_ok=True)

    val_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    eval_dataset = torchvision.datasets.ImageFolder(root=dataset.root, transform=val_transform)

    # Collect high-confidence correct predictions per class
    class_samples = {i: [] for i in range(len(classes))}

    with torch.no_grad():
        for idx in test_indices:
            if all(len(v) >= num_samples for v in class_samples.values()):
                break

            img, label = eval_dataset[idx]
            img_input = img.unsqueeze(0).to(device)
            output = model(img_input)
            probs = F.softmax(output, dim=1)
            pred = output.argmax(1).item()
            conf = probs[0, pred].item()

            if pred == label and len(class_samples[label]) < num_samples:
                class_samples[label].append((idx, conf))

    for cls in class_samples:
        class_samples[cls] = sorted(class_samples[cls], key=lambda x: -x[1])[:num_samples]

    # Generate occlusion maps
    # Gray value in normalized space: (0.5 - 0.5) / 0.5 = 0.0
    occlude_value = 0.0
    img_size = 512
    map_size = (img_size - patch_size) // stride + 1

    for cls_idx, samples in class_samples.items():
        for i, (idx, base_conf) in enumerate(samples):
            img, label = eval_dataset[idx]
            img_input = img.unsqueeze(0).to(device)

            sensitivity_map = np.zeros((map_size, map_size))

            with torch.no_grad():
                for row in range(map_size):
                    for col in range(map_size):
                        occluded = img_input.clone()
                        y = row * stride
                        x = col * stride
                        occluded[:, :, y:y+patch_size, x:x+patch_size] = occlude_value

                        output = model(occluded)
                        probs = F.softmax(output, dim=1)
                        conf_drop = base_conf - probs[0, cls_idx].item()
                        sensitivity_map[row, col] = conf_drop

            # Resize to full image
            sensitivity_resized = cv2.resize(sensitivity_map, (img_size, img_size),
                                            interpolation=cv2.INTER_LINEAR)

            # Original image (denormalize)
            orig = img.squeeze().cpu().numpy()
            orig = (orig * 0.5 + 0.5)
            orig = np.clip(orig, 0, 1)

            # Save side-by-side
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))

            axes[0].imshow(orig, cmap="gray", vmin=0, vmax=1)
            axes[0].set_title(f"{classes[cls_idx]} (conf={base_conf:.3f})")
            axes[0].axis("off")

            axes[1].imshow(orig, cmap="gray", vmin=0, vmax=1)
            im = axes[1].imshow(sensitivity_resized, cmap="hot", alpha=0.5,
                                vmin=0, vmax=max(sensitivity_resized.max(), 0.01))
            axes[1].set_title("Occlusion Sensitivity (64x64, stride 32)")
            axes[1].axis("off")

            plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="Confidence drop")
            plt.tight_layout()
            save_path = os.path.join(occ_dir, f"{classes[cls_idx]}_{i}.png")
            plt.savefig(save_path, dpi=150)
            plt.close()

        print(f"  {classes[cls_idx]}: {len(samples)} samples saved")

    print(f"\n  Saved to {occ_dir}/\n")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Paths
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    processed_dir = os.path.join(project_root, "data", "processed")
    splits_path = os.path.join(project_root, "data", "splits.json")
    checkpoint_path = os.path.join(project_root, "checkpoints", "best_manga_cnn.pth")
    results_dir = os.path.join(project_root, "results")

    os.makedirs(results_dir, exist_ok=True)

    print(f"Evaluation on {device}\n")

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
    run_occlusion(model, dataset, test_indices, classes, device, results_dir)

    print("=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
