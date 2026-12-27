import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models as tv_models


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class MangaResNet(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.in_channels = 16
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        self.layer1 = self._make_layer(16, stride=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.layer2 = self._make_layer(32, stride=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.layer3 = self._make_layer(64, stride=1)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.layer4 = self._make_layer(128, stride=1)
        self.pool4 = nn.MaxPool2d(2, 2)
        self.layer5 = self._make_layer(256, stride=1)
        self.pool5 = nn.MaxPool2d(2, 2)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)

    def _make_layer(self, out_channels, stride):
        layer = ResidualBlock(self.in_channels, out_channels, stride)
        self.in_channels = out_channels
        return nn.Sequential(layer)

    def gradcam_target_layer(self) -> nn.Module:
        return self.layer5[-1]

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(self.layer1(x))
        x = self.pool2(self.layer2(x))
        x = self.pool3(self.layer3(x))
        x = self.pool4(self.layer4(x))
        x = self.pool5(self.layer5(x))
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class MangaCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.conv1a = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1a = nn.BatchNorm2d(16)
        self.conv1b = nn.Conv2d(16, 16, kernel_size=3, padding=1)
        self.bn1b = nn.BatchNorm2d(16)

        self.conv2a = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2a = nn.BatchNorm2d(32)
        self.conv2b = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn2b = nn.BatchNorm2d(32)

        self.conv3a = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3a = nn.BatchNorm2d(64)
        self.conv3b = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn3b = nn.BatchNorm2d(64)

        self.conv4a = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn4a = nn.BatchNorm2d(128)
        self.conv4b = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4b = nn.BatchNorm2d(128)

        self.conv5a = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn5a = nn.BatchNorm2d(256)
        self.conv5b = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn5b = nn.BatchNorm2d(256)

        self.pool = nn.MaxPool2d(2, 2)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)

    def gradcam_target_layer(self) -> nn.Module:
        return self.conv5b

    def forward(self, x):
        x = F.relu(self.bn1a(self.conv1a(x)))
        x = self.pool(F.relu(self.bn1b(self.conv1b(x))))
        x = F.relu(self.bn2a(self.conv2a(x)))
        x = self.pool(F.relu(self.bn2b(self.conv2b(x))))
        x = F.relu(self.bn3a(self.conv3a(x)))
        x = self.pool(F.relu(self.bn3b(self.conv3b(x))))
        x = F.relu(self.bn4a(self.conv4a(x)))
        x = self.pool(F.relu(self.bn4b(self.conv4b(x))))
        x = F.relu(self.bn5a(self.conv5a(x)))
        x = self.pool(F.relu(self.bn5b(self.conv5b(x))))
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def _style_pool(feat: torch.Tensor) -> torch.Tensor:
    """Channel-wise mean + std pooling capturing micro-textural style statistics."""
    mean = feat.mean(dim=(2, 3))
    std = feat.var(dim=(2, 3), unbiased=False).add(1e-6).sqrt()
    return torch.cat([mean, std], dim=1)


class MultiScaleTextureCNN(nn.Module):
    """5-block CNN fusing multi-scale (mean, std) style statistics from blocks 2, 3, and 5."""

    def __init__(self, num_classes: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.block5 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool2d(2, 2)
        feat_dim = (32 + 64 + 256) * 2  # 704
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes),
        )

    def gradcam_target_layer(self) -> nn.Module:
        return self.block5[3]

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.pool(self.block1(x))
        h2 = self.block2(h1)
        s2 = _style_pool(h2)
        h3 = self.block3(self.pool(h2))
        s3 = _style_pool(h3)
        h4 = self.pool(self.block4(self.pool(h3)))
        h5 = self.block5(h4)
        s5 = _style_pool(h5)
        return torch.cat([s2, s3, s5], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_features(x))


class DualStreamFFTCNN(nn.Module):
    """Fuses multi-scale spatial texture statistics with a 2D FFT log-magnitude spectrum branch."""

    def __init__(self, num_classes: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.spatial = MultiScaleTextureCNN(num_classes=num_classes, dropout=dropout)
        # Replace spatial head with pure feature extractor fusion
        self.spatial_dim = 704
        self.spatial.head = nn.Identity()

        self.freq_branch = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.freq_dim = 256  # mean + std of 128 channels
        fused_dim = self.spatial_dim + self.freq_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes),
        )

    def gradcam_target_layer(self) -> nn.Module:
        return self.spatial.gradcam_target_layer()

    def _fft_spectrum(self, x: torch.Tensor) -> torch.Tensor:
        # Compute 2D real FFT in fp32 for bf16 numerical stability
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            spec = torch.fft.rfft2(x.float(), norm="ortho")
            spec_ri = torch.view_as_real(spec)
            mag = torch.log1p(torch.sqrt(spec_ri[..., 0].square() + spec_ri[..., 1].square() + 1e-12))
            # Center low frequencies vertically via fftshift along height
            mag = torch.fft.fftshift(mag, dim=2)
            mag = F.adaptive_avg_pool2d(mag, (128, 64))
            # Per-sample standardization removes global brightness/energy scaling
            mean = mag.mean(dim=(2, 3), keepdim=True)
            std = mag.std(dim=(2, 3), keepdim=True).clamp_min(1e-5)
            normed = (mag - mean) / std
        return normed.to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s_feat = self.spatial.extract_features(x)
        f_in = self._fft_spectrum(x)
        f_feat = _style_pool(self.freq_branch(f_in))
        return self.classifier(torch.cat([s_feat, f_feat], dim=1))


def build_resnet18_grayscale(num_classes: int = 4, pretrained: bool = False) -> nn.Module:
    weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
    model = tv_models.resnet18(weights=weights)
    old_conv = model.conv1
    new_conv = nn.Conv2d(1, old_conv.out_channels, kernel_size=7, stride=2, padding=3, bias=False)
    if pretrained:
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
    model.conv1 = new_conv
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.gradcam_target_layer = lambda: model.layer4[-1]  # type: ignore[attr-defined]
    return model


def build_model(model_name: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    key = model_name.lower()
    if key == "cnn":
        return MangaCNN(num_classes=num_classes)
    if key == "resnet":
        return MangaResNet(num_classes=num_classes)
    if key == "multiscale":
        return MultiScaleTextureCNN(num_classes=num_classes)
    if key == "fft_cnn":
        return DualStreamFFTCNN(num_classes=num_classes)
    if key == "resnet18":
        return build_resnet18_grayscale(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unsupported model '{model_name}'; choose cnn|resnet|multiscale|fft_cnn|resnet18")
