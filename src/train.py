import os
import sys
import json
import time
import random
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
import torchvision
import torchvision.transforms as transforms
from PIL import ImageFile

sys.path.insert(0, os.path.dirname(__file__))
from model import MangaCNN

ImageFile.LOAD_TRUNCATED_IMAGES = True


def get_chapter_key(filepath):
    """Extract chapter key from patch filename for split grouping."""
    filename = os.path.splitext(os.path.basename(filepath))[0]
    # Filename: {series}_{chapter}_{page}_r{row}_c{col}
    # Strip _r{row}_c{col} (last 2 underscore segments) and _{page} (third from last)
    # Chapter key = everything up to and including chapter number
    parts = filename.rsplit("_", 3)
    return parts[0]  # series_chapter


def generate_splits(dataset, processed_dir, splits_path, seed=42):
    """Split dataset indices by chapter: 80% train, 10% val, 10% test per artist."""
    rng = random.Random(seed)

    # Group indices by (class, chapter_key)
    class_chapters = {}  # {class_idx: {chapter_key: [indices]}}

    for idx in range(len(dataset)):
        filepath, label = dataset.samples[idx]
        chapter_key = get_chapter_key(filepath)

        if label not in class_chapters:
            class_chapters[label] = {}
        if chapter_key not in class_chapters[label]:
            class_chapters[label][chapter_key] = []
        class_chapters[label][chapter_key].append(idx)

    train_indices = []
    val_indices = []
    test_indices = []

    # Per-class chapter-based split
    for label in sorted(class_chapters.keys()):
        chapters = list(class_chapters[label].keys())
        rng.shuffle(chapters)

        n = len(chapters)
        train_end = int(n * 0.8)
        val_end = int(n * 0.9)

        for chapter in chapters[:train_end]:
            train_indices.extend(class_chapters[label][chapter])
        for chapter in chapters[train_end:val_end]:
            val_indices.extend(class_chapters[label][chapter])
        for chapter in chapters[val_end:]:
            test_indices.extend(class_chapters[label][chapter])

    # Save for reproducibility
    split_data = {
        "seed": seed,
        "train": train_indices,
        "val": val_indices,
        "test": test_indices,
    }

    os.makedirs(os.path.dirname(splits_path), exist_ok=True)
    with open(splits_path, "w") as f:
        json.dump(split_data, f)

    print(f"  Split saved to {splits_path}")
    print(f"  Train: {len(train_indices)}, Val: {len(val_indices)}, Test: {len(test_indices)}\n")

    return train_indices, val_indices, test_indices


def load_splits(splits_path):
    """Load existing split from JSON."""
    with open(splits_path, "r") as f:
        split_data = json.load(f)
    return split_data["train"], split_data["val"], split_data["test"]


class Tee:
    """Duplicate stdout to a file."""
    def __init__(self, filepath):
        self.file = open(filepath, "w")
        self.stdout = sys.stdout

    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()
        sys.stdout = self.stdout


def main():
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Hyperparameters
    batch_size = 32
    epochs = 50
    lr = 1e-3
    weight_decay = 1e-2
    patience = 7
    num_workers = 8
    seed = 67

    # Paths
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    processed_dir = os.path.join(project_root, "data", "processed")
    splits_path = os.path.join(project_root, "data", "splits.json")
    checkpoint_dir = os.path.join(project_root, "checkpoints")
    runs_dir = os.path.join(project_root, "runs")

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(runs_dir, exist_ok=True)

    # Tee stdout to a log file
    log_path = os.path.join(runs_dir, f"log_{int(time.time())}.txt")
    tee = Tee(log_path)
    sys.stdout = tee

    # Seed for reproducibility
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    # Transforms
    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    val_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # Dataset
    print("Loading dataset...\n")
    full_dataset = torchvision.datasets.ImageFolder(root=processed_dir, transform=train_transform)
    val_dataset = torchvision.datasets.ImageFolder(root=processed_dir, transform=val_transform)

    classes = full_dataset.classes
    num_classes = len(classes)
    print(f"  Classes: {classes}")
    print(f"  Total samples: {len(full_dataset)}\n")

    # Split by chapter
    if os.path.exists(splits_path):
        print("Loading existing split...\n")
        train_indices, val_indices, test_indices = load_splits(splits_path)
    else:
        print("Generating chapter-based split...\n")
        train_indices, val_indices, test_indices = generate_splits(
            full_dataset, processed_dir, splits_path, seed=seed
        )

    train_dataset = Subset(full_dataset, train_indices)
    val_subset = Subset(val_dataset, val_indices)
    test_subset = Subset(val_dataset, test_indices)

    # Weighted sampler for class imbalance
    train_labels = [full_dataset.targets[i] for i in train_indices]
    class_counts = Counter(train_labels)
    class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}
    sample_weights = [class_weights[label] for label in train_labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    print(f"  Train class distribution: {dict(class_counts)}")
    print(f"  Using WeightedRandomSampler for balanced batches\n")

    # DataLoaders
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True
    )

    val_loader = DataLoader(
        dataset=val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True
    )

    test_loader = DataLoader(
        dataset=test_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True
    )

    # Model
    print("Initializing and compiling model...\n")
    model = MangaCNN(num_classes=num_classes).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}\n")

    if device.type == "cuda":
        model = torch.compile(model, mode="reduce-overhead")

    # Optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # Loss function
    loss_function = nn.CrossEntropyLoss()

    # AMP setup (BF16 on Blackwell, no scaler needed)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    # Resume support
    resume_path = os.path.join(checkpoint_dir, "resume.pth")
    start_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0
    run_log = []

    if os.path.exists(resume_path):
        print("Resuming from checkpoint...\n")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"]
        best_val_loss = ckpt["best_val_loss"]
        patience_counter = ckpt["patience_counter"]
        run_log = ckpt["run_log"]
        print(f"  Resumed at epoch {start_epoch + 1}, best val loss: {best_val_loss:.4f}\n")

    print(f"Start training on {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  AMP: {'BF16' if use_amp else 'disabled'}")
    print(f"  Batch size: {batch_size}, LR: {lr}, Epochs: {epochs}\n")

    start_time = time.time()

    for epoch in range(start_epoch, epochs):
        # Training
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()

            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outputs = model(inputs)
                    loss = loss_function(outputs, labels)
            else:
                outputs = model(inputs)
                loss = loss_function(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            if i % 100 == 99:
                print(f"  Epoch [{epoch+1}/{epochs}], Batch [{i+1}/{len(train_loader)}], "
                      f"Loss: {running_loss/100:.4f}\n")
                running_loss = 0.0

        train_acc = 100.0 * correct / total

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        class_correct = Counter()
        class_total = Counter()

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)

                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        outputs = model(inputs)
                        loss = loss_function(outputs, labels)
                else:
                    outputs = model(inputs)
                    loss = loss_function(outputs, labels)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

                for label, pred in zip(labels, predicted):
                    class_total[label.item()] += 1
                    if label == pred:
                        class_correct[label.item()] += 1

        val_loss /= len(val_loader)
        val_acc = 100.0 * val_correct / val_total

        # Per-class accuracy
        print(f"  Epoch {epoch+1} — Train Acc: {train_acc:.2f}%, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        for cls_idx in range(num_classes):
            cls_acc = 100.0 * class_correct[cls_idx] / class_total[cls_idx] if class_total[cls_idx] > 0 else 0
            print(f"    {classes[cls_idx]}: {cls_acc:.1f}%")
        print()

        # Log metrics
        epoch_metrics = {
            "epoch": epoch + 1,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
        }
        run_log.append(epoch_metrics)

        # Checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            checkpoint_path = os.path.join(checkpoint_dir, "best_manga_cnn.pth")
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  New best val loss! Model saved to {checkpoint_path}\n")
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/{patience})\n")

        # Early stopping
        if patience_counter >= patience:
            print(f"  Early stopping triggered at epoch {epoch+1}\n")
            break

        # Save resume checkpoint
        torch.save({
            "epoch": epoch + 1,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "patience_counter": patience_counter,
            "run_log": run_log,
        }, resume_path)

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"  Learning rate for next epoch: {current_lr:.6f}\n")

    # Final Summary
    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time/60:.2f} minutes")
    print(f"  Best val loss: {best_val_loss:.4f}")
    print(f"  Best checkpoint: {checkpoint_dir}/best_manga_cnn.pth\n")

    # Remove resume checkpoint (training finished)
    if os.path.exists(resume_path):
        os.remove(resume_path)

    # Save run log
    run_log_path = os.path.join(runs_dir, f"run_{int(time.time())}.json")
    with open(run_log_path, "w") as f:
        json.dump(run_log, f, indent=2)
    print(f"  Training log saved to {run_log_path}\n")

    # Test Evaluation
    print("Evaluating on test set...\n")

    # Load best checkpoint
    best_state = torch.load(os.path.join(checkpoint_dir, "best_manga_cnn.pth"), map_location=device, weights_only=True)
    # Handle torch.compile prefix
    clean_state = {}
    for key, value in best_state.items():
        clean_key = key.replace("_orig_mod.", "")
        clean_state[clean_key] = value

    eval_model = MangaCNN(num_classes=num_classes).to(device)
    eval_model.load_state_dict(clean_state)
    eval_model.eval()

    test_correct = 0
    test_total = 0
    test_class_correct = Counter()
    test_class_total = Counter()

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = eval_model(inputs)
            _, predicted = outputs.max(1)
            test_total += labels.size(0)
            test_correct += predicted.eq(labels).sum().item()

            for label, pred in zip(labels, predicted):
                test_class_total[label.item()] += 1
                if label == pred:
                    test_class_correct[label.item()] += 1

    test_acc = 100.0 * test_correct / test_total
    print(f"  Test Accuracy: {test_acc:.2f}%")
    for cls_idx in range(num_classes):
        cls_acc = 100.0 * test_class_correct[cls_idx] / test_class_total[cls_idx] if test_class_total[cls_idx] > 0 else 0
        print(f"    {classes[cls_idx]}: {cls_acc:.1f}%")
    print()

    print(f"  Full log saved to {log_path}")
    tee.close()


if __name__ == "__main__":
    main()
