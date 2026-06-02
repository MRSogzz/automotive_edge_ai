# -*- coding: utf-8 -*-
"""
src/train/trainer.py

YOLOv8 微調訓練器，支援：
- quick mode（小資料快速驗證）
- full mode（正式訓練）
- 自動記錄訓練指標
"""

import os
import sys
import time
import json
import yaml
import shutil
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

import torch
from ultralytics import YOLO

ROOT = Path(__file__).parent.parent.parent


@dataclass
class TrainResult:
    """訓練結果，方便後續 benchmark 比較"""
    model_name:      str
    dataset_name:    str
    epochs_ran:      int
    best_map50:      float
    best_map50_95:   float
    train_time_sec:  float
    model_size_mb:   float
    weights_path:    str
    metrics_history: list = field(default_factory=list)

    def save(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
        print(f"  ✓ 訓練結果儲存 → {out_path}")


class AutomotiveTrainer:
    """
    車載視覺模型訓練器。

    使用範例：
        trainer = AutomotiveTrainer(config_path="configs/experiment.yaml")
        result = trainer.train(mode=\"quick\")
        print(f"Best mAP50: {result.best_map50:.3f}")
    """

    def __init__(self, config_path: str = "configs/experiment.yaml"):
        self.config_path = ROOT / config_path
        self.cfg         = self._load_config()
        self.mode        = self.cfg.get("mode", "quick")

    def _load_config(self) -> dict:
        with open(self.config_path, encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _get_dataset_yaml(self) -> Optional[Path]:
        """
        取得資料集 yaml 路徑。
        quick mode：優先找 coco128 或 sample_yolo
        full mode：找 BDD100K
        """
        if self.mode == "quick":
            # 優先用已下載的樣本
            candidates = [
                ROOT / "data" / "processed" / "sample_yolo" / "dataset.yaml",
                # ultralytics 內建 coco128
            ]
            for p in candidates:
                if p.exists():
                    return p
            # fallback：直接用 coco128 名稱（ultralytics 會自動下載）
            return "coco128.yaml"
        else:
            bdd_yaml = ROOT / "data" / "processed" / "bdd100k" / "dataset.yaml"
            if not bdd_yaml.exists():
                raise FileNotFoundError(
                    f"找不到 BDD100K dataset yaml: {bdd_yaml}\n"
                    "請先執行 python scripts/prepare_bdd100k.py"
                )
            return bdd_yaml

    def _get_train_params(self) -> dict:
        """依 mode 回傳訓練超參數"""
        mode_cfg   = self.cfg["train"][self.mode]
        model_cfg  = self.cfg["model"][self.mode]

        # ─── 🎯 核心修復點：實做 GPU 優先的智能偵測與 Fallback 機制 ───
        # 1. 優先檢查 YAML 的設定，如果沒有設定或原本設定為 cpu，改為嘗試使用 GPU (0)
        device_cfg = mode_cfg.get("device", "0")
        if str(device_cfg).lower() == "cpu":
            device_cfg = "0"

        # 2. 進行智慧偵測：檢查 CUDA (GPU) 是否真正可用
        if torch.cuda.is_available():
            device = int(device_cfg) if str(device_cfg).isdigit() else 0
            print(f"  💡 智慧偵測：偵測到可用 GPU，已自動將訓練裝置指定為 -> CUDA:{device}")
        else:
            device = "cpu"
            print("  ⚠ 智慧偵測：未偵測到相容的 CUDA 環境，已自動 Fallback 安全退回 -> CPU 模式")

        return {
            "epochs":       mode_cfg["epochs"],
            "batch":        mode_cfg["batch_size"],
            "lr0":          mode_cfg["lr0"],
            "imgsz":        model_cfg["img_size"],
            "device":       device,
            "optimizer":    self.cfg["train"]["optimizer"],
            "weight_decay": self.cfg["train"]["weight_decay"],
            "save_period":  self.cfg["train"]["save_period"],
            "project":      str(ROOT / "runs" / "train"),
            "name":         f"{self.mode}_exp",
            "exist_ok":     True,
            "verbose":      True,
            "plots":        True,
        }

    def train(self, mode: Optional[str] = None) -> TrainResult:
        """
        執行訓練。

        Args:
            mode: "quick" 或 "full"。None 則用 config 設定。

        Returns:
            TrainResult 包含 mAP、路徑等關鍵指標
        """
        if mode:
            self.mode = mode

        print("\n" + "═" * 60)
        print(f"  開始訓練 [{self.mode.upper()} MODE]")
        print("═" * 60)

        model_name  = self.cfg["model"][self.mode]["detection"]
        dataset     = self._get_dataset_yaml()
        train_params = self._get_train_params()

        print(f"  模型    : {model_name}")
        print(f"  資料集  : {dataset}")
        print(f"  Epochs  : {train_params['epochs']}")
        print(f"  Batch   : {train_params['batch']}")
        print(f"  裝置    : {train_params['device']}")
        print(f"  圖片大小: {train_params['imgsz']}")

        # 載入預訓練模型
        model_path = ROOT / "models" / "pretrained" / model_name
        if model_path.exists():
            model = YOLO(str(model_path))
            print(f"  ✓ 載入本地預訓練模型：{model_path}")
        else:
            model = YOLO(model_name)   # 自動從 Ultralytics 下載
            print(f"  ↓ 下載預訓練模型：{model_name}")
            # 儲存到本地快取
            model_path.parent.mkdir(parents=True, exist_ok=True)

        # ── 訓練 ──────────────────────────────────────────
        t_start = time.time()
        results = model.train(data=str(dataset), **train_params)
        t_end   = time.time()

        # ── 解析訓練結果 ──────────────────────────────────
        train_time = t_end - t_start
        best_weights = Path(results.save_dir) / "weights" / "best.pt"

        # 取得最佳 mAP（從 results.results_dict 或 CSV）
        try:
            best_map50    = float(results.results_dict.get("metrics/mAP50(B)", 0))
            best_map50_95 = float(results.results_dict.get("metrics/mAP50-95(B)", 0))
        except Exception:
            best_map50    = 0.0
            best_map50_95 = 0.0

        model_size_mb = (
            best_weights.stat().st_size / 1024 / 1024
            if best_weights.exists() else 0.0
        )

        # ── 複製最佳權重到統一路徑 ────────────────────────
        out_weights = ROOT / "models" / "finetuned" / f"{self.mode}_best.pt"
        out_weights.parent.mkdir(parents=True, exist_ok=True)
        if best_weights.exists():
            shutil.copy2(best_weights, out_weights)
            print(f"\\n  ✓ 最佳權重 → {out_weights}")

        result = TrainResult(
            model_name      = model_name,
            dataset_name    = str(dataset),
            epochs_ran      = train_params["epochs"],
            best_map50      = best_map50,
            best_map50_95   = best_map50_95,
            train_time_sec  = train_time,
            model_size_mb   = model_size_mb,
            weights_path    = str(out_weights),
        )

        result.save(ROOT / "benchmarks" / f"train_{self.mode}.json")

        print(f"\\n  ═══ 訓練完成 ═══")
        print(f"  mAP50     : {best_map50:.4f}")
        print(f"  mAP50-95  : {best_map50_95:.4f}")
        print(f"  訓練時間  : {train_time / 60:.1f} 分鐘")
        print(f"  模型大小  : {model_size_mb:.1f} MB")

        return result