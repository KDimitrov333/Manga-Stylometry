import os
import sys
import json
import random
import argparse
import time
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
import torchvision
import torchvision.transforms as transforms
from PIL import ImageFile

sys.path.insert(0, os.path.dirname(__file__))
from model import MangaCNN, MangaResNet

ImageFile.LOAD_TRUNCATED_IMAGES = True


def get_chapter_key(filepath):
    filename = os.path.splitext(os.path.basename(filepath))[0]
    parts = filename.rsplit("_", 3)
    return parts[0]


def generate_splits(dataset, splits_path, seed=42):
    rng = random.Random(seed)

    class_chapters = {}
    for idx in range(len(dataset)):
        filepath, label = dataset.samples[idx]
        chapter_key = get_chapter_key(filepath)
        if label not in class_chapters:
            class_chapters[label] = {}
        if chapter_key not in class_chapters[label]:
            class_chapters[label][chapter_key] = []
        class_chapters[label][chapter_key].append(idx)

    train_indices, val_indices, test_indices = [], [], []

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

    os.makedirs(os.path.dirname(splits_path), exist_ok=True)
    with open(splits_path, "w") as f:
        json.dump({"seed": seed, "train": train_indices, "val": val_indices, "test": test_indices}, f)

    print(f"Split saved: Train={len(train_indices)}, Val={len(val_indices)}, Test={len(test_indices)}")
    return train_indices, val_indices, test_indices


def main():
    start_setup = time.time()
    parser = argparse.ArgumentParser(description="Train Manga Stylometry Model")
    parser.add_argument("--model", type=str, default="cnn", choices=["cnn", "resnet"], help="Model architecture")
    args = parser.parse_args()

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
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint_filename = "best_manga_cnn.pth" if args.model == "cnn" else "best_manga_resnet.pth"
    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_filename)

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
    full_dataset = torchvision.datasets.ImageFolder(root=processed_dir, transform=train_transform)
    val_dataset = torchvision.datasets.ImageFolder(root=processed_dir, transform=val_transform)
    classes = full_dataset.classes
    num_classes = len(classes)
    print(f"Classes: {classes}, Total samples: {len(full_dataset)}")

    # Chapter-based split
    if os.path.exists(splits_path):
        with open(splits_path, "r") as f:
            split_data = json.load(f)
        train_indices, val_indices, test_indices = split_data["train"], split_data["val"], split_data["test"]
    else:
        train_indices, val_indices, test_indices = generate_splits(full_dataset, splits_path, seed=seed)

    train_dataset = Subset(full_dataset, train_indices)
    val_subset = Subset(val_dataset, val_indices)
    test_subset = Subset(val_dataset, test_indices)

    # Weighted sampler for class imbalance
    train_labels = [full_dataset.targets[i] for i in train_indices]
    class_counts = Counter(train_labels)
    class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}
    sample_weights = [class_weights[label] for label in train_labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler,
                              num_workers=num_workers, pin_memory=True, persistent_workers=True)  # RTX 5050 optimization
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True, persistent_workers=True)

    # Model
    if args.model == "resnet":
        model = MangaResNet(num_classes=num_classes).to(device)
    else:
        model = MangaCNN(num_classes=num_classes).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model.upper()} | Parameters: {total_params:,}")

    # RTX 5050 optimization: torch.compile with reduce-overhead mode
    if device.type == "cuda":
        model = torch.compile(model, mode="reduce-overhead")

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    loss_function = nn.CrossEntropyLoss()

    # RTX 5050 optimization: BF16 automatic mixed precision
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    best_val_loss = float("inf")
    patience_counter = 0

    setup_duration = time.time() - start_setup
    print(f"Setup complete in {setup_duration:.2f}s (Data loading, Model init, Compile)")
    print(f"Training on {device} | Batch size: {batch_size}, LR: {lr}, Epochs: {epochs}")

    total_train_start = time.time()
    epoch_times = []

    for epoch in range(epochs):
        epoch_start = time.time()
        # Training
        model.train()
        correct = 0
        total = 0

        for inputs, labels in train_loader:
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

            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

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

        print(f"Epoch {epoch+1}/{epochs} | Train Acc: {train_acc:.2f}%, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        for cls_idx in range(num_classes):
            cls_acc = 100.0 * class_correct[cls_idx] / class_total[cls_idx] if class_total[cls_idx] > 0 else 0
            print(f"  {classes[cls_idx]}: {cls_acc:.1f}%")

        # Checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(f" - Saved best model to {checkpoint_filename}")
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

        scheduler.step()

        epoch_duration = time.time() - epoch_start
        epoch_times.append(epoch_duration)
        print(f"Epoch duration: {epoch_duration:.2f}s")

    total_train_duration = time.time() - total_train_start
    avg_epoch_time = sum(epoch_times) / len(epoch_times) if epoch_times else 0

    print("\n" + "="*30)
    print("TRAINING SUMMARY")
    print(f"Total Training Time: {total_train_duration/60:.2f} minutes")
    print(f"Average Epoch Time: {avg_epoch_time:.2f}s")
    print("="*30)

    # Test evaluation
    print("\nEvaluating on test set")
    best_state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    # Strip torch.compile prefix from state dict keys
    clean_state = {k.replace("_orig_mod.", ""): v for k, v in best_state.items()}

    if args.model == "resnet":
        eval_model = MangaResNet(num_classes=num_classes).to(device)
    else:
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
    print(f"Test Accuracy: {test_acc:.2f}%")
    for cls_idx in range(num_classes):
        cls_acc = 100.0 * test_class_correct[cls_idx] / test_class_total[cls_idx] if test_class_total[cls_idx] > 0 else 0
        print(f"  {classes[cls_idx]}: {cls_acc:.1f}%")


if __name__ == "__main__":
    main()
