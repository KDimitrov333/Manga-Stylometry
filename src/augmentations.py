"""Scan-invariant augmentations to prevent scanlation compression/scale shortcuts."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from numbers import Real

import cv2
import numpy as np
from PIL import Image
from torchvision import transforms


def _is_finite_real(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _validate_probability(p: float) -> None:
    if not _is_finite_real(p) or not (0.0 <= float(p) <= 1.0):
        raise ValueError(f"Invalid probability p={p!r}; expected finite value in [0.0, 1.0]")


def _validate_positive_range(bounds: Sequence[float], name: str) -> tuple[float, float]:
    if isinstance(bounds, (str, bytes, bytearray)) or not isinstance(bounds, Sequence) or len(bounds) != 2:
        raise ValueError(f"Invalid {name}: {bounds!r}; expected a length-2 sequence of finite numbers")
    lo, hi = bounds
    if not (_is_finite_real(lo) and _is_finite_real(hi)):
        raise ValueError(f"Invalid {name}: {bounds!r}; bounds must be finite real numbers")
    lo_f = float(lo)
    hi_f = float(hi)
    if not (0.0 < lo_f <= hi_f):
        raise ValueError(f"Invalid {name}: [{lo}, {hi}]; expected 0 < lo <= hi")
    return (lo_f, hi_f)


class RandomJPEGCompression:
    """In-memory JPEG encode/decode jitter to erase raw PNG-vs-JPG compression shortcuts."""

    def __init__(self, min_q: int = 65, max_q: int = 95, p: float = 0.7) -> None:
        if isinstance(min_q, bool) or not isinstance(min_q, int):
            raise ValueError(f"Invalid JPEG quality min_q={min_q!r}; expected non-bool int")
        if isinstance(max_q, bool) or not isinstance(max_q, int):
            raise ValueError(f"Invalid JPEG quality max_q={max_q!r}; expected non-bool int")
        if not (1 <= min_q <= max_q <= 100):
            raise ValueError(f"Invalid JPEG quality bounds: [{min_q}, {max_q}]")
        _validate_probability(p)
        self.min_q = min_q
        self.max_q = max_q
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        arr = np.array(img.convert("L"), dtype=np.uint8)
        quality = random.randint(self.min_q, self.max_q)
        ok, buf = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return img
        decoded = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if decoded is None:
            return img
        return Image.fromarray(decoded)


class RandomGammaContrast:
    """Mild gamma and linear contrast jitter simulating scanner/threshold variation."""

    def __init__(
        self,
        gamma_range: tuple[float, float] = (0.85, 1.15),
        contrast_range: tuple[float, float] = (0.85, 1.15),
        p: float = 0.5,
    ) -> None:
        self.gamma_range = _validate_positive_range(gamma_range, "gamma_range")
        self.contrast_range = _validate_positive_range(contrast_range, "contrast_range")
        _validate_probability(p)
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        arr = np.array(img.convert("L"), dtype=np.float32) / 255.0
        gamma = random.uniform(*self.gamma_range)
        contrast = random.uniform(*self.contrast_range)
        arr = np.power(np.clip(arr, 1e-6, 1.0), gamma)
        mean = float(np.mean(arr))
        arr = (arr - mean) * contrast + mean
        out = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(out)


class RandomScaleCrop:
    """Random slight scale jitter followed by center crop/pad back to `size x size`."""

    def __init__(
        self,
        scale_range: tuple[float, float] = (0.9, 1.1),
        size: int = 512,
        p: float = 0.5,
    ) -> None:
        self.scale_range = _validate_positive_range(scale_range, "scale_range")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"Invalid size={size!r}; expected positive non-bool int")
        _validate_probability(p)
        self.size = size
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        arr = np.array(img.convert("L"), dtype=np.uint8)
        h, w = arr.shape[:2]
        scale = random.uniform(*self.scale_range)
        new_w = max(8, int(round(w * scale)))
        new_h = max(8, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(arr, (new_w, new_h), interpolation=interp)

        # Crop or reflect-pad back to exact (size, size)
        canvas = np.full((self.size, self.size), 255, dtype=np.uint8)
        y_src = max(0, (new_h - self.size) // 2)
        x_src = max(0, (new_w - self.size) // 2)
        y_dst = max(0, (self.size - new_h) // 2)
        x_dst = max(0, (self.size - new_w) // 2)
        copy_h = min(self.size, new_h)
        copy_w = min(self.size, new_w)
        canvas[y_dst : y_dst + copy_h, x_dst : x_dst + copy_w] = resized[
            y_src : y_src + copy_h, x_src : x_src + copy_w
        ]
        return Image.fromarray(canvas)


def build_train_transform(
    use_scan_aug: bool = True,
    patch_size: int = 512,
    jpeg_p: float = 0.7,
    jpeg_min_q: int = 65,
    jpeg_max_q: int = 95,
) -> transforms.Compose:
    ops: list = [
        transforms.Grayscale(num_output_channels=1),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=5, fill=255),
    ]
    if use_scan_aug:
        ops.extend(
            [
                RandomScaleCrop(scale_range=(0.9, 1.1), size=patch_size, p=0.5),
                RandomGammaContrast(gamma_range=(0.85, 1.15), contrast_range=(0.85, 1.15), p=0.5),
                RandomJPEGCompression(min_q=jpeg_min_q, max_q=jpeg_max_q, p=jpeg_p),
            ]
        )
    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=[0.5], std=[0.5])])
    return transforms.Compose(ops)


def build_eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )
