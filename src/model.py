import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class MangaResNet(nn.Module):
    def __init__(self, num_classes=4):
        super(MangaResNet, self).__init__()
        self.in_channels = 16

        # Initial layer
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        # ResNet Blocks (mirrors MangaCNN stages)
        self.layer1 = self._make_layer(16, stride=1)   # Block 1
        self.pool1 = nn.MaxPool2d(2, 2)

        self.layer2 = self._make_layer(32, stride=1)   # Block 2
        self.pool2 = nn.MaxPool2d(2, 2)

        self.layer3 = self._make_layer(64, stride=1)   # Block 3
        self.pool3 = nn.MaxPool2d(2, 2)

        self.layer4 = self._make_layer(128, stride=1)  # Block 4
        self.pool4 = nn.MaxPool2d(2, 2)

        self.layer5 = self._make_layer(256, stride=1)  # Block 5
        self.pool5 = nn.MaxPool2d(2, 2)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)

    def _make_layer(self, out_channels, stride):
        layers = []
        layers.append(ResidualBlock(self.in_channels, out_channels, stride))
        self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))

        x = self.layer1(x)
        x = self.pool1(x)

        x = self.layer2(x)
        x = self.pool2(x)

        x = self.layer3(x)
        x = self.pool3(x)

        x = self.layer4(x)
        x = self.pool4(x)

        x = self.layer5(x)
        x = self.pool5(x)

        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class MangaCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(MangaCNN, self).__init__()

        # Block 1
        self.conv1a = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1a = nn.BatchNorm2d(16)
        self.conv1b = nn.Conv2d(16, 16, kernel_size=3, padding=1)
        self.bn1b = nn.BatchNorm2d(16)

        # Block 2
        self.conv2a = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2a = nn.BatchNorm2d(32)
        self.conv2b = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn2b = nn.BatchNorm2d(32)

        # Block 3
        self.conv3a = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3a = nn.BatchNorm2d(64)
        self.conv3b = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn3b = nn.BatchNorm2d(64)

        # Block 4
        self.conv4a = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn4a = nn.BatchNorm2d(128)
        self.conv4b = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4b = nn.BatchNorm2d(128)

        # Block 5
        self.conv5a = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn5a = nn.BatchNorm2d(256)
        self.conv5b = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn5b = nn.BatchNorm2d(256)

        # Pooling
        self.pool = nn.MaxPool2d(2, 2)

        # GAP and Classifier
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
