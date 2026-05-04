import torch
import torch.nn as nn
import torch.nn.functional as F


class MangaCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(MangaCNN, self).__init__()

        # Block 1 (1 -> 16 channels, 512 -> 256 spatial)
        self.conv1a = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1a = nn.BatchNorm2d(16)
        self.conv1b = nn.Conv2d(16, 16, kernel_size=3, padding=1)
        self.bn1b = nn.BatchNorm2d(16)

        # Block 2 (16 -> 32 channels, 256 -> 128 spatial)
        self.conv2a = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2a = nn.BatchNorm2d(32)
        self.conv2b = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn2b = nn.BatchNorm2d(32)

        # Block 3 (32 -> 64 channels, 128 -> 64 spatial)
        self.conv3a = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3a = nn.BatchNorm2d(64)
        self.conv3b = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn3b = nn.BatchNorm2d(64)

        # Block 4 (64 -> 128 channels, 64 -> 32 spatial)
        self.conv4a = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn4a = nn.BatchNorm2d(128)
        self.conv4b = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4b = nn.BatchNorm2d(128)

        # Block 5 (128 -> 256 channels, 32 -> 16 spatial)
        self.conv5a = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn5a = nn.BatchNorm2d(256)
        self.conv5b = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn5b = nn.BatchNorm2d(256)

        # Pooling
        self.pool = nn.MaxPool2d(2, 2)

        # GAP + Classifier
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        # Block 1
        x = F.relu(self.bn1a(self.conv1a(x)))
        x = F.relu(self.bn1b(self.conv1b(x)))
        x = self.pool(x)

        # Block 2
        x = F.relu(self.bn2a(self.conv2a(x)))
        x = F.relu(self.bn2b(self.conv2b(x)))
        x = self.pool(x)

        # Block 3
        x = F.relu(self.bn3a(self.conv3a(x)))
        x = F.relu(self.bn3b(self.conv3b(x)))
        x = self.pool(x)

        # Block 4
        x = F.relu(self.bn4a(self.conv4a(x)))
        x = F.relu(self.bn4b(self.conv4b(x)))
        x = self.pool(x)

        # Block 5
        x = F.relu(self.bn5a(self.conv5a(x)))
        x = F.relu(self.bn5b(self.conv5b(x)))
        x = self.pool(x)

        # GAP + Classifier
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


if __name__ == "__main__":
    model = MangaCNN()
    test_input = torch.randn(2, 1, 512, 512)
    output = model(test_input)
    print(f"Output shape: {output.shape}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
