# Manga-Stylometry

[![CI](https://github.com/KDimitrov333/Manga-Stylometry/actions/workflows/ci.yml/badge.svg)](https://github.com/KDimitrov333/Manga-Stylometry/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2B-ee4c2c.svg)](requirements.txt)

**Cross-Series Manga Authorship Attribution: Scale Normalization, Dual-Stream FFT Stylometry, Low-Pass Ablation, and Assistant-Attribution Auditing.**

Manga strips away color and relies on monochromatic micro-texture—screentone density, cross-hatching rhythm, and ink-stroke weight. In v2, this project moves beyond same-series chapter splits to test whether compact, single-channel CNNs genuinely learn *author style* or instead exploit **resolution confounds, scan compression, and series-specific artifacts** across **5 artists, 14 series, 5,875 pages, and 35,151 height-normalized (`1440px`) `512×512` grayscale patches**.

---

## Headline Findings (v2)

1. **Same-Series vs. Cross-Series Gap:** Under a strict same-series chapter split, `DualStreamFFTCNN` (`fft_cnn_chapter`, 1.52M params) reaches **91.51% patch accuracy** (**90.74% Macro-F1**, ECE **3.74%**) and **96.69% page-level accuracy** (**96.19% Macro-F1** across 604 pages). On **completely unseen series**, accuracy drops sharply to **43.45%–47.13% patch** (**43.25%–51.90% page**)—still **2.2×–2.6×** above the 20% five-class random baseline, showing real transferable style alongside strong series/era/scan domain shift.
2. **Scan-Invariant Augmentations Help Out-of-Distribution:** Adding JPEG compression, gamma/contrast jitter, and random scale cropping slightly reduces same-series validation Macro-F1 (`96.04% → 95.08%`, `-0.96 pp`), yet improves unseen-series test **patch Macro-F1 by `+3.18 pp`** (`38.75% → 41.93%`), **page-level Macro-F1 by `+5.74 pp`** (`38.27% → 44.01%`), and sharply improves blur σ=1 retention (`-0.79 pp` vs. `-5.84 pp` without augmentations).
3. **High-Frequency Causal Dependency (Low-Pass Ablation):** Gaussian blur collapses `fft_cnn_chapter` at σ = 1 (`91.51% → 17.58%`). All cross-series models collapse to near-chance (`20.40%–22.40%`) by σ = 2, confirming reliance on high-frequency textural detail.
4. **Assistant-Attribution Probe (`Duranki` / Studio Gaga):** Quarantining *Duranki* (widely credited to Kentaro Miura's Studio Gaga assistants) completely outside train/val/test yields a **`-18.05 pp` drop** in Miura attribution (`80.69% → 62.64%`), a **`-21.33 pp` drop** in mean `P(Miura)` (`74.91% → 53.58%`), and **`+65.4%` higher predictive entropy** (`0.4664 → 0.7712`) compared to unseen solo Miura (*Giganto Maxia*).
5. **Honest Error Audit (Grad-CAM & Calibration):** Cross-series evaluation exposes severe overconfidence (**ECE rises from `3.74%` in-series to `24.55%–30.67%` cross-series**), and Grad-CAM inspection reveals residual shortcut features on multi-language scanlation text and panel borders (details below).

---

## Dataset v2 (Height-Normalized & Expanded)

Auditing the original v1 dataset revealed two major confounds: a **2.3× physical resolution mismatch** across series (`800px` in *Eyeshield 21* vs. `1824px` in *Billy Bat*) and **format correlation** (lossy `.jpg` vs. lossless `.png` across authors). v2 enforces canonical `1440px` height normalization before `512×512` patch extraction (`stride=384`, `max_patches_per_page=12` highest-variance deterministic cap, `min_dim=800px`, `max_aspect_ratio=2.2`, pure monochrome filtering) and expands *Kentaro Miura* (+193 pages *Giganto Maxia*) and *Junji Ito* (+420 pages *Uzumaki*, +200 pages *Tomie*).

| Artist | Train/Val Series (Cross-Series Split) | Unseen Test Holdout Series | Pages | Saved Patches |
| :--- | :--- | :--- | :---: | :---: |
| **Junji Ito** | *Uzumaki* (2,515) | *Tomie* (1,205) | 620 | 3,720 |
| **Kentaro Miura** | *Berserk* (6,807) | *Giganto Maxia* (1,331) *(+ *Duranki* 811 quarantined)* | 1,466 | 8,949 |
| **Naoki Urasawa** | *Monster* (8,435), *Billy Bat* (2,280) | *Pluto* (431), *20th Century Boys* (168) | 1,888 | 11,314 |
| **Tatsuki Fujimoto** | *Chainsaw Man* (3,721) | *Fire Punch* (492), *Short Story Collection* (1,146) | 894 | 5,359 |
| **Yusuke Murata** | *One-Punch Man* (4,458) | *Eyeshield 21* (1,351) | 1,007 | 5,809 |
| **Total** | **25,066 train / 3,150 val** | **6,124 test** *(+ 811 quarantined)* | **5,875** | **35,151** |

- **Cross-series split (`series`):** `25,066` train / `3,150` val / `6,124` unseen-series test (`1,029` test pages).
- **Same-series chapter split (`chapter`):** `26,997` train / `3,658` val / `3,685` test (`604` test pages).
- **`Duranki` (811 patches, 136 pages):** Excluded from *all* train, validation, and test splits and used strictly as an out-of-distribution assistant-attribution probe.

---

## Controlled 5-Run Benchmark Matrix

All five models were trained on an RTX 5050 Laptop GPU (`bf16` AMP, `NHWC` channels-last, `cudnn.benchmark=True`, `batch_size=32`, `epochs=6`, `12,000` balanced samples/epoch, Macro-F1 checkpointing, ~8.8–9.2 min/run, peak VRAM `3914.7–3917.3 MB`) and exported as `.safetensors`.

| Run Tag | Model | Split | Scan Aug | Params | Val Macro-F1 | Patch Acc | Patch Macro-F1 | Page Acc | Page Macro-F1 | ECE ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fft_cnn_chapter`** | `DualStreamFFTCNN` | `chapter` | Yes | 1,521,589 | 87.41% | **91.51%** | **90.74%** | **96.69%** | **96.19%** | **3.74%** |
| **`cnn_series`** | `MangaCNN` | `series` | Yes | 1,181,749 | 94.15% | **47.13%** | **44.27%** | **51.90%** | **48.17%** | **24.55%** |
| **`multiscale_series`** | `MultiScaleTextureCNN` | `series` | Yes | 1,362,645 | 94.68% | 45.43% | 43.58% | 48.59% | 47.19% | 27.86% |
| **`fft_cnn_series`** | `DualStreamFFTCNN` | `series` | Yes | 1,521,589 | 95.08% | 44.91% | 41.93% | 46.84% | 44.01% | 30.36% |
| **`fft_cnn_series_noaug`** | `DualStreamFFTCNN` | `series` | No | 1,521,589 | **96.04%** | 43.45% | 38.75% | 43.25% | 38.27% | 30.67% |

*Page-level metrics use mean predicted probability aggregation across all patches on a page (`1,029` pages for `series`, `604` pages for `chapter`). Majority-vote scores are archived in `results/eval_*.json`.*

![Model Comparison: Patch vs. Page-Level Macro-F1](docs/assets/model_comparison_v2.png)

### Low-Pass Filter Ablation (`Patch Test Accuracy %` vs. Gaussian Blur `σ`)

| Run Tag | `σ=0` | `σ=1` | `σ=2` | `σ=3` | `σ=5` | `σ=7` | `σ=10` | `σ=15` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fft_cnn_chapter` | **91.51%** | 17.58% | 21.93% | 18.70% | 18.26% | 18.10% | 17.20% | 20.52% |
| `cnn_series` | 47.13% | 33.36% | 22.11% | 22.16% | 22.27% | 22.52% | 22.84% | 23.22% |
| `multiscale_series` | 45.43% | 39.26% | 22.29% | 22.26% | 19.99% | 17.86% | 17.28% | 17.57% |
| `fft_cnn_series` | 44.91% | **44.12%** | 22.40% | 22.34% | 22.31% | 19.42% | 17.46% | 16.07% |
| `fft_cnn_series_noaug` | 43.45% | 37.61% | 20.40% | 19.76% | 19.68% | 19.68% | 19.53% | 18.53% |

*Five-class random chance baseline: **20.00%**.*

![Low-Pass Filter Ablation Across Architectures & Splits](docs/assets/ablation_comparison.png)

---

## Assistant Attribution Probe: *Duranki* (Studio Gaga)

Evaluating `fft_cnn_series` (trained strictly on *Berserk* for Miura) on held-out solo Miura (*Giganto Maxia*, `1,331` patches) versus quarantined assistant-led *Duranki* (`811` patches):

| Metric | Solo Miura (*Giganto Maxia*) | *Duranki* (Studio Gaga) | Shift |
| :--- | :---: | :---: | :---: |
| **Predicted Kentaro Miura (%)** | **80.69%** | 62.64% | **-18.05 pp** |
| **Mean `P(Kentaro_Miura)`** | **74.91%** | 53.58% | **-21.33 pp** |
| **Mean Predictive Entropy `H` (nats)** | **0.4664** | 0.7712 | **+65.4%** |

*Full `Duranki` prediction distribution: `Kentaro_Miura` 62.64%, `Naoki_Urasawa` 18.25%, `Tatsuki_Fujimoto` 17.39%, `Junji_Ito` 0.86%, `Yusuke_Murata` 0.86%.*

![Duranki (Studio Gaga) Attribution Probe](docs/assets/duranki_probe.png)

---

## Architecture (`DualStreamFFTCNN`)

`src/model.py` provides three compact architectures—`MangaCNN` (`1.18M`), `MultiScaleTextureCNN` (`1.36M`, parallel `3×3` / `5×5` / dilated `3×3` inception-style stem), and `DualStreamFFTCNN` (`1.52M`, spatial CNN fused with a 2D log-magnitude FFT frequency branch using NVRTC-safe `torch.view_as_real`):

```mermaid
flowchart LR
    IN["Input Patch\n1×512×512"] --> SP["Spatial Stream\n5× Conv Blocks\n(16→32→64→128→256)"]
    IN --> FFT["2D rfft2 Log-Magnitude\n(view_as_real safe)\nFreq Conv Encoder"]
    SP --> GAP1["Global Avg Pool\n256-d"]
    FFT --> GAP2["Global Avg Pool\n64-d"]
    GAP1 --> CAT["Concatenate\n320-d"]
    GAP2 --> CAT
    CAT --> FC["Linear\n5 Classes"]
```

The FFT stream adds only ~3% epoch runtime overhead on RTX 5050 (`bf16` + `NHWC`).

---

## Confusion Matrices & Grad-CAM Inspection

| Cross-Series (`fft_cnn_series`, Patch F1 41.9%) | Same-Series Chapter (`fft_cnn_chapter`, Patch F1 90.7%) |
| :---: | :---: |
| ![Cross-series confusion matrix](docs/assets/cm_fft_cnn_series.png) | ![Chapter-split confusion matrix](docs/assets/cm_fft_cnn_chapter.png) |

| Cross-Series Grad-CAM (`fft_cnn_series`) | Same-Series Chapter Grad-CAM (`fft_cnn_chapter`) |
| :---: | :---: |
| ![Cross-series Grad-CAM](docs/assets/gradcam_fft_cnn_series.png) | ![Chapter-split Grad-CAM](docs/assets/gradcam_fft_cnn_chapter.png) |

---

## Limitations & Error Analysis

- **Residual Scanlation Text & Gutter Shortcuts:** Visual Grad-CAM inspection exposes mixed-language scanlation text and panel borders in raw MangaDex downloads (e.g., cropped lettering in *Fire Punch* and sign borders in *20th Century Boys*). Filtering speech bubbles/text boxes with a lightweight detector or OCR mask is the highest-leverage next step before claiming pure ink-texture invariance.
- **Format & Era Shift Across Series:** *Junji Ito* achieved only **10.87% recall** cross-series (`fft_cnn_series`, `899/1,205` *Tomie* patches predicted as *Naoki Urasawa*), compared to **90.52% recall** under chapter split. *Tomie* (early JPEG scans) differs both artistically and in scan encoding from *Uzumaki* (later PNG scans). Multi-series training per author and balanced format representation remain essential.
- **Calibration Shift:** While `fft_cnn_chapter` is well-calibrated (`ECE = 3.74%`), all cross-series models are heavily overconfident (`ECE = 24.55%–30.67%`). Temperature scaling on a held-out *series* validation split is recommended for deployment.
- **Why `MangaCNN` Beat `DualStreamFFTCNN` on Raw Cross-Series Score:** Under a 6-epoch budget with heavy domain shift, the extra capacity of the FFT branch slightly overfits series-specific spectral peaks (`44.91%` vs. `47.13%`), though `fft_cnn_series` exhibits the strongest σ = 1 blur robustness (`44.12%`, `-0.79 pp`).

---

## Checkpoint Security Verification

Trained weights are saved exclusively in **zero-execution `.safetensors`** format rather than Python `pickle`/`.pth`. Scanning the primary checkpoint with [`artifact-gate`](https://github.com/KDimitrov333/artifact-gate) yields:

```text
DECISION: PASS (exit=0) | duration=6.27 ms | findings: C=0 H=0 M=0 L=0 | cves: C=0 H=0 M=0 L=0
```

---

## Repository Structure

```text
Manga-Stylometry/
├── configs/
│   └── base.yaml                  # Canonical v2 data, augmentation, training & split config
├── src/
│   ├── augmentations.py           # Scan-invariant JPEG, gamma/contrast & scale-crop transforms
│   ├── splits.py                  # Leak-free chapter & cross-series splits + Duranki quarantine
│   ├── model.py                   # MangaCNN, MultiScaleTextureCNN, DualStreamFFTCNN, ResNet-18
│   ├── train.py                   # NHWC bf16 AMP trainer, Macro-F1 checkpointing, .safetensors
│   └── evaluate.py                # Patch/page metrics, ECE, blur ablation, Grad-CAM, Duranki probe
├── helper_scripts/
│   ├── probe_expansion.py         # MangaDex metadata/resolution/chroma auditor
│   ├── fetch_expansion.py         # Filtered monochrome page fetcher
│   ├── preprocess_pages.py        # 1440px height-normalized 512×512 patcher & dataset_stats.json
│   └── plot_results.py            # Reproducible Matplotlib figure generator from results/*.json
├── tests/                         # Unit tests for API, splits, v2 models, augs & evaluation
├── docs/assets/                   # Verified v2 & legacy evaluation PNG figures
└── .github/workflows/ci.yml       # Ruff lint + CPU unit tests
```

---

## Quickstart & CLI

```bash
# Install dependencies (Python 3.12+)
pip install -r requirements.txt

# Run unit tests (no dataset or GPU required)
PYTHONPATH=".:src:helper_scripts" python -m unittest discover -s tests -v

# Lint with Ruff
ruff check src tests helper_scripts

# 1. Re-patch raw pages at canonical 1440px height -> data/processed_v2/
python helper_scripts/preprocess_pages.py --target-height 1440 --out-dir data/processed_v2

# 2. Train DualStreamFFTCNN on cross-series split (add --no-scan-aug for ablation)
python src/train.py --model fft_cnn --split series --epochs 6 --patience 3 \
  --samples-per-epoch 12000 --run-tag fft_cnn_series

# 3. Evaluate with blur ablation, Grad-CAM grid, and Duranki assistant probe
python src/evaluate.py --model fft_cnn \
  --checkpoint checkpoints/best_fft_cnn_series.safetensors \
  --split series --tag fft_cnn_series --with-ablation --with-gradcam --with-duranki-probe

# 4. Regenerate summary plots
python helper_scripts/plot_results.py
```

---

## Development & Verification

Originally developed as an AUBG Deep Learning research project and substantially upgraded in v2 to audit dataset confounds, add cross-series and assistant-attribution benchmarks, and ship zero-execution `.safetensors` checkpoints. Code refactoring, augmentation/split scaffolding, unit test suites, and documentation packaging were completed with AI-assisted coding workflows and verified via Ruff, automated unit tests, live RTX 5050 training/evaluation runs, and visual plot/Grad-CAM inspection.

## Citation

```bibtex
@software{dimitrov2026mangastylometry,
  author = {Dimitrov, Kaloyan},
  title = {Manga-Stylometry: Cross-Series Authorship Attribution, Low-Pass Ablation, and Assistant-Attribution Auditing},
  year = {2026},
  institution = {American University in Bulgaria / ILLC, University of Amsterdam},
  url = {https://github.com/KDimitrov333/Manga-Stylometry}
}
```

## License

Licensed under the [MIT License](LICENSE).
