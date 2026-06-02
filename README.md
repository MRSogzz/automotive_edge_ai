# 車載邊緣端影像感知系統

即時車道線偵測與物件偵測 Pipeline：訓練 → ONNX 匯出 → INT8 量化 → 邊緣 Benchmark。

---

## 授權聲明

**本專案僅供學術研究與個人學習使用。**

| 元件 | 授權 | 說明 |
|------|------|------|
| 本專案程式碼 | MIT | 自由使用 |
| YOLOv8 (Ultralytics) | AGPL-3.0 | 研究免費；商業用途需購買[企業授權](https://www.ultralytics.com/license) |
| PyTorch / torchvision | BSD-3-Clause | 寬鬆授權，可商業使用 |
| ONNX / ONNX Runtime | MIT | 寬鬆授權，可商業使用 |
| OpenCV | Apache 2.0 | 寬鬆授權，可商業使用 |
| BDD100K 資料集 | UC Berkeley | 非商業研究免費；商業用途請聯繫 [UC Berkeley OTL](https://otl.berkeley.edu/) |
| COCO / coco128 | CC BY 4.0 | 標明出處即可商業使用 |
| TensorRT | NVIDIA SLA | 使用免費；再發行需 NVIDIA 授權 |

> 模型權重（`.pt`、`.onnx`、`.trt`）與資料集不包含在此 Repository 中，請依下方說明自行下載。

---

## 快速開始

```bash
# 1. 建立虛擬環境
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. 安裝依賴
pip install -r requirements.txt

# 3. 下載樣本資料（不需帳號，約 7 MB）
python scripts/download_sample_data.py

# 4. 一鍵執行完整 Pipeline
python scripts/run_experiment.py --mode quick
```

---

## 專案結構

```
automotive_edge_ai/
├── configs/                      # 訓練與量化參數設定
├── data/                         # 不進 git，請自行下載
│   ├── raw/                      # 原始資料集
│   ├── processed/                # 轉換為 YOLO 格式後的資料
│   └── calibration/              # INT8 量化校準圖
├── models/                       # 不進 git，訓練後自動產生
│   ├── pretrained/               # 預訓練權重
│   ├── finetuned/                # 微調後的 .pt 檔
│   └── quantized/                # ONNX / TRT 模型
├── src/
│   ├── train/trainer.py          # YOLOv8 微調訓練器
│   ├── quantize/quantizer.py     # FP16 / INT8 量化
│   ├── deploy/benchmarker.py     # 推論效能量測
│   └── utils/visualize.py       # 圖表產生工具
├── scripts/
│   ├── download_sample_data.py   # 下載 coco128 樣本
│   ├── prepare_bdd100k.py        # BDD100K 轉 YOLO 格式
│   └── run_experiment.py         # 一鍵執行 Pipeline
├── notebooks/
│   └── experiment_analysis.ipynb # 互動式結果分析
├── benchmarks/                   # 不進 git，執行後產生
└── results/                      # 不進 git，執行後產生
```

---

## 資料集下載

### 樣本資料（快速實驗，不需帳號）
```bash
python scripts/download_sample_data.py
# 透過 Ultralytics 自動下載 coco128（約 7 MB）
```

### BDD100K（正式訓練）
1. 至 https://bdd-data.berkeley.edu/ 申請帳號
2. 下載 `bdd100k_images_100k.zip`（約 6.9 GB）與 `bdd100k_labels_release.zip`
3. 解壓至 `data/raw/bdd100k/`
4. 執行轉換腳本：
```bash
python scripts/prepare_bdd100k.py
```

---

## Pipeline 模式

| 模式 | 資料集 | Epochs | 目的 |
|------|--------|--------|------|
| `quick` | coco128（約 100 張）| 5 | 驗證整條 Pipeline 可正常執行 |
| `full` | BDD100K（70K 張）| 100 | 正式訓練 |

```bash
# Quick 模式（無 GPU 也可執行）
python scripts/run_experiment.py --mode quick

# 正式訓練
python scripts/run_experiment.py --mode full

# 跳過訓練，直接使用現有權重進行量化
python scripts/run_experiment.py --weights path/to/model.pt
```

---

## 硬體需求

| 規格 | 最低需求 | 建議 |
|------|--------|------|
| GPU | 無（可用 CPU）| NVIDIA RTX 3060 8 GB 以上 |
| RAM | 16 GB | 32 GB |
| 儲存空間 | 200 GB SSD | 500 GB NVMe |
| 作業系統 | Windows 10 / Ubuntu 20.04 | Ubuntu 22.04 |

無 GPU 可使用 [Google Colab](https://colab.research.google.com/) 或 [Kaggle Notebooks](https://www.kaggle.com/code)（免費 T4 GPU）。

---

## 開發路線

| 階段 | 目標 | 資料量 | 預估時間 |
|------|------|--------|---------|
| Phase 0（現在）| Pipeline 驗通 | 100 張樣本 | 1–2 天 |
| Phase 1 | 模型微調初版 | BDD100K 10K subset | 1 週 |
| Phase 2 | 量化 + Benchmark | 同上 | 3–5 天 |
| Phase 3 | 全量資料正式訓練 | BDD100K 70K | 依 GPU 而定 |