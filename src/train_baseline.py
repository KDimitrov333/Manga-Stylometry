import json
import os
import random
from collections import Counter

import torch
import torchvision
from PIL import ImageFile
from torch import nn, optim
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

ImageFile.LOAD_TRUNCATED_IMAGES = True


def main():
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
    checkpoint_path = os.path.join(checkpoint_dir, "best_resnet18.pth")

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

    # Load existing split
    with open(splits_path) as f:
        split_data = json.load(f)
    train_indices, val_indices, test_indices = split_data["train"], split_data["val"], split_data["test"]
    print(f"Train: {len(train_indices)}, Val: {len(val_indices)}, Test: {len(test_indices)}")

    train_dataset = Subset(full_dataset, train_indices)
    val_subset = Subset(val_dataset, val_indices)
    test_subset = Subset(val_dataset, test_indices)

    # Weighted sampler for class imbalance
    train_labels = [full_dataset.targets[i] for i in train_indices]
    class_counts = Counter(train_labels)
    class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}
    sample_weights = [class_weights[label] for label in train_labels]
    if sample_weights:
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    else:
        sampler = None

    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler,
                              num_workers=num_workers, pin_memory=(device.type == "cuda"),
                              persistent_workers=(num_workers > 0))  # RTX 5050 optimization
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=(device.type == "cuda"),
                            persistent_workers=(num_workers > 0))
    test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=(device.type == "cuda"),
                             persistent_workers=(num_workers > 0))

    # ResNet-18 with modified input (grayscale) and output (4 classes)
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(512, num_classes)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    loss_function = nn.CrossEntropyLoss()

    # RTX 5050 optimization: BF16 automatic mixed precision
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    best_val_loss = float("inf")
    checkpoint_saved = False
    patience_counter = 0

    print(f"Training on {device} | Batch size: {batch_size}, LR: {lr}, Epochs: {epochs}")

    for epoch in range(epochs):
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

        train_acc = 100.0 * correct / total if total > 0 else 0.0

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

        val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else float("inf")
        val_acc = 100.0 * val_correct / val_total if val_total > 0 else 0.0

        print(f"Epoch {epoch+1}/{epochs} | Train Acc: {train_acc:.2f}%, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        for cls_idx in range(num_classes):
            cls_acc = 100.0 * class_correct[cls_idx] / class_total[cls_idx] if class_total[cls_idx] > 0 else 0
            print(f"  {classes[cls_idx]}: {cls_acc:.1f}%")

        # Checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
            checkpoint_saved = True
            print(" - Saved best model")
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

        scheduler.step()

    # Test evaluation
    print("\nEvaluating on test set...")
    if not checkpoint_saved or not os.path.exists(checkpoint_path):
        print(f"No checkpoint saved during training ({checkpoint_path}); skipping test evaluation.")
        return

    best_state = torch.load(checkpoint_path, map_location=device, weights_only=True)

    eval_model = resnet18()
    eval_model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    eval_model.fc = nn.Linear(512, num_classes)
    eval_model.load_state_dict(best_state)
    eval_model = eval_model.to(device)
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

    if test_total == 0:
        print("Test Accuracy: N/A (empty test set)")
        return

    test_acc = 100.0 * test_correct / test_total
    print(f"Test Accuracy: {test_acc:.2f}%")
    for cls_idx in range(num_classes):
        cls_acc = 100.0 * test_class_correct[cls_idx] / test_class_total[cls_idx] if test_class_total[cls_idx] > 0 else 0
        print(f"  {classes[cls_idx]}: {cls_acc:.1f}%")


if __name__ == "__main__":
    main()
