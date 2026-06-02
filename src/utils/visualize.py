# -*- coding: utf-8 -*-
"""
src/utils/visualize.py

訓練曲線與 benchmark 對比圖表。
產生可直接放進報告的圖表。
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(__file__).parent.parent.parent

# 使用乾淨的樣式
# 修改 src/utils/visualize.py 檔案頂部的設定區塊：

# ─── 🎯 核心修正：將字型改為微軟正黑體，解決中文方框問題 ───
plt.rcParams.update({
    "font.sans-serif":    ["Microsoft JhengHei", "DejaVu Sans"], # 優先使用微軟正黑體
    "font.family":        "sans-serif",                           # 確保切換為無襯線字型家族
    "axes.unicode_minus": False,                                  # 修正負號「-」可能變方框的問題
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.3,
    "grid.linestyle":     "--",
    "figure.dpi":         150,                                    # 稍微提高解析度讓文字更清晰
})

COLORS = {
    "fp32": "#4C72B0",
    "fp16": "#55A868",
    "int8": "#C44E52",
}


def plot_benchmark_comparison(
    benchmark_json: Path,
    output_path: Optional[Path] = None,
) -> Path:
    """
    產生量化精度對比長條圖（延遲 + FPS + 模型大小）。
    """
    with open(benchmark_json, encoding="utf-8") as f:
        data = json.load(f)

    if output_path is None:
        output_path = ROOT / "results" / "benchmark_comparison.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("量化效能對比 (Quantization Performance)", fontsize=14, fontweight="bold")

    precisions = [p for p in ["fp32", "fp16", "int8"] if p in data]
    colors     = [COLORS[p] for p in precisions]

    # ── 圖 1：延遲（越低越好）────────────────────────────
    ax = axes[0]
    latencies = [data[p]["latency_mean_ms"] for p in precisions]
    p95s      = [data[p]["latency_p95_ms"]  for p in precisions]
    bars = ax.bar(precisions, latencies, color=colors, alpha=0.85, zorder=3)
    ax.errorbar(
        range(len(precisions)),
        latencies,
        yerr=[0] * len(precisions),
        fmt="none", color="gray", capsize=5, linewidth=1
    )
    # P95 標記
    for i, (lat, p95) in enumerate(zip(latencies, p95s)):
        ax.plot([i - 0.3, i + 0.3], [p95, p95], "k--", linewidth=1, alpha=0.5)
        ax.text(i, lat + max(latencies) * 0.02, f"{lat:.1f}", ha="center",
                va="bottom", fontsize=9, fontweight="bold")
    ax.set_title("推論延遲 (Latency)")
    ax.set_ylabel("毫秒 (ms)  ↓ 越低越好")
    ax.set_xticks(range(len(precisions)))
    ax.set_xticklabels([p.upper() for p in precisions])
    _annotate_improvement(ax, latencies, precisions, higher_is_better=False)

    # ── 圖 2：FPS（越高越好）─────────────────────────────
    ax = axes[1]
    fpss = [data[p]["fps_mean"] for p in precisions]
    bars = ax.bar(precisions, fpss, color=colors, alpha=0.85, zorder=3)
    for i, fps in enumerate(fpss):
        ax.text(i, fps + max(fpss) * 0.02, f"{fps:.1f}", ha="center",
                va="bottom", fontsize=9, fontweight="bold")
    ax.axhline(y=30, color="red", linestyle="--", alpha=0.6, linewidth=1)
    ax.text(len(precisions) - 1, 31, "目標 30 FPS", ha="right",
            fontsize=8, color="red", alpha=0.8)
    ax.set_title("吞吐量 (Throughput)")
    ax.set_ylabel("FPS  ↑ 越高越好")
    ax.set_xticks(range(len(precisions)))
    ax.set_xticklabels([p.upper() for p in precisions])
    _annotate_improvement(ax, fpss, precisions, higher_is_better=True)

    # ── 圖 3：模型大小（越小越好）────────────────────────
    ax = axes[2]
    sizes = [data[p]["model_size_mb"] for p in precisions]
    bars  = ax.bar(precisions, sizes, color=colors, alpha=0.85, zorder=3)
    for i, s in enumerate(sizes):
        ax.text(i, s + max(sizes) * 0.02, f"{s:.1f} MB", ha="center",
                va="bottom", fontsize=9, fontweight="bold")
    ax.set_title("模型大小 (Model Size)")
    ax.set_ylabel("MB  ↓ 越小越好")
    ax.set_xticks(range(len(precisions)))
    ax.set_xticklabels([p.upper() for p in precisions])
    _annotate_improvement(ax, sizes, precisions, higher_is_better=False)

    # 圖例
    legend_patches = [
        mpatches.Patch(color=COLORS[p], alpha=0.85, label=p.upper())
        for p in precisions
    ]
    fig.legend(handles=legend_patches, loc="lower center",
               ncol=len(precisions), bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close()

    print(f"  ✓ Benchmark 圖表 → {output_path}")
    return output_path


def _annotate_improvement(ax, values, precisions, higher_is_better: bool):
    """在長條圖上標注相對 FP32 的改善百分比"""
    if "fp32" not in precisions or len(precisions) < 2:
        return
    fp32_val = values[precisions.index("fp32")]
    for i, (p, v) in enumerate(zip(precisions, values)):
        if p == "fp32":
            continue
        pct = (v - fp32_val) / fp32_val * 100
        if higher_is_better:
            label = f"+{pct:.0f}%" if pct > 0 else f"{pct:.0f}%"
            color = "green" if pct > 0 else "red"
        else:
            label = f"-{abs(pct):.0f}%" if pct < 0 else f"+{pct:.0f}%"
            color = "green" if pct < 0 else "red"
        ax.text(i, v * 0.5, label, ha="center", va="center",
                fontsize=8, color="white", fontweight="bold")


def plot_training_curves(
    results_dir: Path,
    output_path: Optional[Path] = None,
) -> Optional[Path]:
    """
    從 Ultralytics 訓練結果目錄讀取 results.csv，畫出訓練曲線。
    """
    import pandas as pd

    csv_path = results_dir / "results.csv"
    if not csv_path.exists():
        print(f"  ⚠ 找不到訓練結果 CSV：{csv_path}")
        return None

    if output_path is None:
        output_path = ROOT / "results" / "training_curves.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("訓練曲線 (Training Curves)", fontsize=14, fontweight="bold")

    epoch = df["epoch"] if "epoch" in df.columns else df.index

    def _safe_plot(ax, col, title, ylabel, color):
        col = col.strip()
        if col in df.columns:
            ax.plot(epoch, df[col], color=color, linewidth=1.5)
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
        else:
            ax.set_title(f"{title} (無資料)")

    _safe_plot(axes[0][0], "train/box_loss",   "訓練 Box Loss",   "Loss",  "#C44E52")
    _safe_plot(axes[0][1], "train/cls_loss",   "訓練 Class Loss", "Loss",  "#4C72B0")
    _safe_plot(axes[1][0], "metrics/mAP50(B)", "mAP@0.5",         "mAP",   "#55A868")
    _safe_plot(axes[1][1], "metrics/mAP50-95(B)", "mAP@0.5:0.95", "mAP",  "#8172B2")

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close()

    print(f"  ✓ 訓練曲線 → {output_path}")
    return output_path


def plot_inference_samples(
    model_path: str,
    image_dir: Path,
    output_path: Optional[Path] = None,
    n_samples: int = 6,
) -> Path:
    """
    視覺化推論結果（偵測框）。
    """
    from ultralytics import YOLO
    import random

    if output_path is None:
        output_path = ROOT / "results" / "inference_samples.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model   = YOLO(model_path)
    imgs    = list(image_dir.glob("*.jpg"))[:n_samples * 3]
    samples = random.sample(imgs, min(n_samples, len(imgs)))

    fig, axes = plt.subplots(2, 3, figsize=(15, 8)) if n_samples >= 6 else \
                plt.subplots(1, n_samples, figsize=(5 * n_samples, 4))
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    fig.suptitle("推論結果樣本 (Inference Samples)", fontsize=14)

    for ax, img_path in zip(axes_flat, samples):
        results = model(str(img_path), verbose=False)
        img_with_boxes = results[0].plot(
            conf=0.25, line_width=2, font_size=10
        )
        # BGR → RGB
        ax.imshow(img_with_boxes[:, :, ::-1])
        ax.axis("off")
        n_det = len(results[0].boxes)
        ax.set_title(f"{img_path.name[:20]}... ({n_det} 偵測)", fontsize=8)

    for ax in axes_flat[len(samples):]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=120)
    plt.close()

    print(f"  ✓ 推論樣本 → {output_path}")
    return output_path
