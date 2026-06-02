# -*- coding: utf-8 -*-
#!/usr/bin/env python3
"""
scripts/prepare_bdd100k.py

BDD100K 資料集預處理：將 BDD100K JSON 標注轉換為 YOLO 格式。
在完成 quick mode 實驗驗證後，準備正式訓練時使用。

調整後的前置條件（適應當前解壓結構）：
  解壓到 data/raw/bdd100k/

目錄結構：
  data/raw/bdd100k/
  ├── train/
  │   ├── images/   （訓練集圖片）
  │   └── labels/   （內含 bdd100k_labels_images_train.json）
  └── val/
      ├── images/   （驗證集圖片）
      └── labels/   （內含 bdd100k_labels_images_val.json）
"""

import sys
import json
import shutil
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# ── 類別設定（與 quick mode 對齊）─────────────────────
BDD100K_CLASSES = {
    "car":           0,
    "truck":         1,
    "bus":           2,
    "person":        3,
    "rider":         4,
    "bike":          5,
    "motor":         6,
    "traffic light": 7,
    "traffic sign":  8,
    "train":         9
}

YOLO_CLASSES = [
    "car", "truck", "bus", "person", "rider",
    "bike", "motor", "traffic_light", "traffic_sign", "train"
]

# ── 路徑設定 ─────────────────────────────────────────
BDD_ROOT = ROOT / "data" / "raw" / "bdd100k"
OUT_ROOT = ROOT / "data" / "processed" / "bdd100k"


def convert_labels(split: str, max_imgs: int = None) -> int:
    """
    將指定 split (train/val) 的 BDD100K JSON 標注轉為 YOLO txt 格式。
    
    🎯 修正重點：適應使用者的新路徑結構
      - 圖片來源: data/raw/bdd100k/{split}/images/
      - JSON 來源: data/raw/bdd100k/{split}/labels/bdd100k_labels_images_{split}.json
    """
    split_dir = BDD_ROOT / split
    img_src_dir = split_dir / "images"
    
    # 智能搜尋 JSON 標注檔（因為有些打包版本檔名大小寫或底線略有不同）
    label_src_dir = split_dir / "labels"
    json_candidates = list(label_src_dir.glob("*.json"))
    
    if not json_candidates:
        print(f"  ❌ 錯誤：在 {label_src_dir} 找不到任何 JSON 標注檔案！")
        return 0
        
    json_path = json_candidates[0]
    print(f"\n  → 正在解析 [{split.upper()}] 標注檔: {json_path.name}")

    # 建立輸出的 YOLO 結構目錄
    img_out_dir = OUT_ROOT / "images" / split
    lbl_out_dir = OUT_ROOT / "labels" / split
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    with open(json_path, "r", encoding="utf-8") as f:
        labels_data = json.load(f)

    # 如果有設定限制數量
    if max_imgs and max_imgs < len(labels_data):
        labels_data = labels_data[:max_imgs]

    success_count = 0

    for item in tqdm(labels_data, desc=f"轉換 {split}"):
        filename = item["name"]
        src_img_path = img_src_dir / filename

        # 檢查該圖片檔案是否真的存在
        if not src_img_path.exists():
            continue

        # 複製圖片到 processed 目錄
        dst_img_path = img_out_dir / filename
        shutil.copy2(src_img_path, dst_img_path)

        # 建立對應的 YOLO 標注檔案 (.txt)
        txt_filename = Path(filename).with_suffix(".txt")
        txt_out_path = lbl_out_dir / txt_filename

        # BDD100K 的預設解析度為 1280x720
        img_w, img_h = 1280, 720

        yolo_lines = []
        if "labels" in item and item["labels"]:
            for obj in item["labels"]:
                category = obj["category"]
                if category not in BDD100K_CLASSES:
                    continue
                if "box2d" not in obj:
                    continue

                class_id = BDD100K_CLASSES[category]
                box2d = obj["box2d"]
                x1 = box2d["x1"]
                y1 = box2d["y1"]
                x2 = box2d["x2"]
                y2 = box2d["y2"]

                # 轉為 YOLO 歸一化格式 [center_x, center_y, width, height]
                box_w = x2 - x1
                box_h = y2 - y1
                cx = x1 + box_w / 2.0
                cy = y1 + box_h / 2.0

                cx_norm = cx / img_w
                cy_norm = cy / img_h
                w_norm  = box_w / img_w
                h_norm  = box_h / img_h

                # 數值邊界防護
                cx_norm = min(max(cx_norm, 0.0), 1.0)
                cy_norm = min(max(cy_norm, 0.0), 1.0)
                w_norm  = min(max(w_norm, 0.0), 1.0)
                h_norm  = min(max(h_norm, 0.0), 1.0)

                yolo_lines.append(f"{class_id} {cx_norm:.6f} {cy_norm:.6f} {w_norm:.6f} {h_norm:.6f}")

        # 寫入產出的 .txt 檔
        with open(txt_out_path, "w", encoding="utf-8") as out_f:
            out_f.write("\n".join(yolo_lines) + "\n")

        success_count += 1

    print(f"  ✓ [{split.upper()}] 完成處理 {success_count} 張圖片與標注。")
    return success_count


def create_dataset_yaml() -> Path:
    """產生 YOLOv8 訓練所需的 dataset.yaml 設定檔"""
    yaml_path = OUT_ROOT / "dataset.yaml"
    
    # 🎯 核心修正：先把路徑轉成字串並將反斜線替換掉，避免在 f-string 內部使用反斜線
    clean_out_root = str(OUT_ROOT.absolute()).replace('\\', '/')
    
    names_str = ""
    for i, name in enumerate(YOLO_CLASSES):
        names_str += f"  {i}: {name}\n"

    # 在 f-string 內直接引用乾淨的變數 clean_out_root
    content = f"""# BDD100K YOLO Dataset (Auto Generated)
path: {clean_out_root}
train: images/train
val: images/val

names:
{names_str}
# 標注類別：{len(BDD100K_CLASSES)} 個 BDD100K 類別 → {len(YOLO_CLASSES)} 個目標類別
"""
    yaml_path.write_text(content, encoding="utf-8")
    print(f"  ✓ dataset.yaml → {yaml_path}")
    return yaml_path


def main():
    import argparse
    parser = argparse.ArgumentParser(description="BDD100K → YOLO 格式轉換")
    parser.add_argument(
        "--max-train", type=int, default=None,
        help="限制訓練集圖片數（測試用，例如 1000）"
    )
    parser.add_argument(
        "--max-val", type=int, default=None,
        help="限制驗證集圖片數"
    )
    args = parser.parse_args()

    print("\n" + "═" * 60)
    print("  BDD100K → YOLO 格式轉換（適應自訂結構版）")
    print("═" * 60)

    # 智慧檢查當前目錄結構
    if not BDD_ROOT.exists():
        print(f"\n  ✗ 找不到 BDD100K 資料根目錄：{BDD_ROOT}")
        return

    # 檢查使用者的 train 與 val 結構是否存在
    if not (BDD_ROOT / "train").exists() or not (BDD_ROOT / "val").exists():
        print(f"\n  ✗ 結構檢查失敗。預期路徑應存在：")
        print(f"    - {BDD_ROOT / 'train'}")
        print(f"    - {BDD_ROOT / 'val'}")
        return

    # 開始轉換
    train_cnt = convert_labels("train", args.max_train)
    val_cnt   = convert_labels("val", args.max_val)

    if train_cnt > 0 or val_cnt > 0:
        create_dataset_yaml()
        print("\n  ✅ BDD100K 資料預處理完美完成！")
        print("  接下來你可以直接切換為 Full Mode 進行正式訓練了。")
    else:
        print("\n  ⚠ 未成功轉換任何圖片，請確認 JSON 檔案與圖片檔名是否匹配。")


if __name__ == "__main__":
    main()