"""Generate publication-grade summary figures strictly from measured results/*.json files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"
    assets_dir = root / "docs" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    evals: dict[str, dict] = {}
    for p in sorted(res_dir.glob("eval_*.json")):
        data = json.loads(p.read_text())
        evals[data["tag"]] = data

    if not evals:
        print("No eval_*.json files found.")
        return

    # 1. Cross-Series vs Chapter-Split Macro-F1 Comparison
    tags = [t for t in sorted(evals.keys()) if "patch_macro_f1" in evals[t]]
    if tags:
        fig, ax = plt.subplots(figsize=(max(8, len(tags) * 1.35), 5.2))
        x = np.arange(len(tags))
        w = 0.36
        patch_f1 = [evals[t]["patch_macro_f1"] for t in tags]
        page_f1 = [evals[t]["page_level"]["mean_prob_macro_f1"] for t in tags]
        bars1 = ax.bar(x - w / 2, patch_f1, w, label="Patch Macro-F1", color="#2b6cb0")
        bars2 = ax.bar(x + w / 2, page_f1, w, label="Page-Level Macro-F1 (Mean Prob)", color="#2f855a")
        ax.set_xticks(x)
        ax.set_xticklabels(tags, rotation=22, ha="right", fontsize=9)
        ax.set_ylabel("Macro-F1 (%)")
        ax.set_ylim(0, 108)
        ax.set_title("Model Comparison: Patch vs. Page-Level Macro-F1 (Scale-Normalized v2 Dataset)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower right")
        for b in list(bars1) + list(bars2):
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
        plt.tight_layout()
        fig.savefig(assets_dir / "model_comparison_v2.png", dpi=150)
        plt.close(fig)
        print("Saved docs/assets/model_comparison_v2.png")

    # 2. Multi-Model Gaussian Low-Pass Blur Ablation Comparison
    ab_tags = [t for t in tags if "blur_ablation" in evals[t]]
    if ab_tags:
        fig, ax = plt.subplots(figsize=(8.2, 5.0))
        colors = ["#2b6cb0", "#c53030", "#2f855a", "#805ad5", "#dd6b20", "#319795"]
        for i, t in enumerate(ab_tags):
            ab = evals[t]["blur_ablation"]
            sigmas = sorted(int(k) for k in ab)
            ys = [ab[str(s)] for s in sigmas]
            ax.plot(sigmas, ys, "o-", linewidth=2, markersize=6, color=colors[i % len(colors)], label=t)
        n_cls = len(evals[ab_tags[0]]["classes"])
        ax.axhline(y=100.0 / n_cls, color="#4a5568", linestyle="--", linewidth=1.2, label=f"Random chance ({100.0/n_cls:.0f}%)")
        ax.set_xlabel("Gaussian Blur Sigma (σ)")
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_ylim(0, 102)
        ax.set_title("Low-Pass Filter Ablation Across Architectures & Splits")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
        plt.tight_layout()
        fig.savefig(assets_dir / "ablation_comparison.png", dpi=150)
        plt.close(fig)
        print("Saved docs/assets/ablation_comparison.png")

    # 3. Duranki (Studio Gaga) Assistant Attribution Probe Plot
    probe_files = sorted(res_dir.glob("duranki_probe_*.json"))
    if probe_files:
        probe = json.loads(probe_files[0].read_text())
        dist = probe["duranki_prediction_dist"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4))
        names = [k.replace("_", " ") for k in dist]
        vals = list(dist.values())
        bar_colors = ["#2b6cb0" if k == "Kentaro_Miura" else "#a0aec0" for k in dist]
        ax1.bar(names, vals, color=bar_colors)
        ax1.set_ylabel("Share of Duranki Patches (%)")
        ax1.set_ylim(0, 105)
        ax1.set_title(f"Duranki (Studio Gaga) Attribution ({probe['tag']})")
        ax1.tick_params(axis="x", rotation=25)
        ax1.grid(axis="y", alpha=0.3)
        for idx, v in enumerate(vals):
            ax1.text(idx, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)

        cats = ["Solo Miura\n(Held-Out)", "Duranki\n(Studio Gaga)"]
        miura_rates = [probe["solo_miura_rate_pct"], probe["duranki_miura_rate_pct"]]
        entropies = [probe["solo_mean_entropy"], probe["duranki_mean_entropy"]]
        ax2.bar(cats, miura_rates, color=["#2f855a", "#dd6b20"], width=0.5)
        ax2.set_ylabel("Attributed to Kentaro Miura (%)")
        ax2.set_ylim(0, 108)
        ax2.set_title("Solo vs. Assistant-Led Attribution & Mean Entropy")
        ax2.grid(axis="y", alpha=0.3)
        for idx, (rate, ent) in enumerate(zip(miura_rates, entropies)):
            ax2.text(idx, rate + 1.5, f"{rate:.1f}%\n(H={ent:.2f})", ha="center", va="bottom", fontsize=8.5)
        plt.tight_layout()
        fig.savefig(assets_dir / "duranki_probe.png", dpi=150)
        plt.close(fig)
        print("Saved docs/assets/duranki_probe.png")


if __name__ == "__main__":
    main()
