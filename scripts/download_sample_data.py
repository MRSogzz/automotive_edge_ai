# -*- coding: utf-8 -*-
#!/usr/bin/env python3
"""
scripts/download_sample_data.py

快速下載小量樣本資料，不需要任何帳號。
使用 COCO val2017 的子集（車輛與行人類別）模擬車載場景，
讓整個 pipeline 在 5 分鐘內跑通。
"""

import os
import sys
import json
import random
import shutil
import urllib.request
from pathlib import Path
from tqdm import tqdm

# 讓腳本從任何目錄執行
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# ── 設定 ──────────────────────────────────────────────
SAMPLE_DIR   = ROOT / "data" / "raw" / "sample"
COCO_DIR     = ROOT / "data" / "raw" / "coco_sample"
YOLO_DIR     = ROOT / "data" / "processed" / "sample_yolo"
CALIB_DIR    = ROOT / "data" / "calibration"
N_TRAIN      = 80    # 訓練集圖片數
N_VAL        = 20    # 驗證集圖片數
N_CALIB      = 50    # INT8 量化校準圖數

# COCO 車載相關類別 id 對應
# https://cocodataset.org/#explore
COCO_CAT_MAP = {
    2:  "car",
    3:  "motorcycle",
    4:  "airplane",
    6:  "bus",
    7:  "train",
    8:  "truck",
    1:  "person",
    18: "dog",       # 偶爾出現在路邊
}

# YOLO 只保留車載相關類別，並重新編號
TARGET_CLASSES = {
    "car":        0,
    "truck":      1,
    "bus":        2,
    "person":     3,
    "motorcycle": 4,
}

COCO_VAL_IMAGES_URL = (
    "http://images.cocodataset.org/zips/val2017.zip"
)
COCO_VAL_ANNOT_URL = (
    "http://images.cocodataset.org/annotations/"
    "annotations_trainval2017.zip"
)


class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url: str, dest: Path, desc: str = "") -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  ✓ 已存在，跳過：{dest.name}")
        return
    print(f"  ↓ 下載中：{desc or dest.name}")
    with DownloadProgressBar(unit="B", unit_scale=True, miniters=1,
                              desc=desc) as t:
        urllib.request.urlretrieve(url, dest, reporthook=t.update_to)


def extract_zip(zip_path: Path, dest_dir: Path) -> None:
    import zipfile
    print(f"  📦 解壓縮：{zip_path.name} → {dest_dir}")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(dest_dir)


def load_coco_annotations(annot_path: Path) -> tuple[list, dict]:
    """載入 COCO 標注，回傳 (image_list, {image_id: [bbox...]}）"""
    print("  📖 載入 COCO 標注...")
    with open(annot_path, encoding="utf-8") as f:
        coco = json.load(f)

    # 建立 image_id → filename 映射
    id_to_info = {img["id"]: img for img in coco["images"]}

    # 過濾只要目標類別的 annotation
    img_ids_with_targets = set()
    annots_by_img: dict[int, list] = {}

    for ann in coco["annotations"]:
        cat_name = COCO_CAT_MAP.get(ann["category_id"])
        if cat_name not in TARGET_CLASSES:
            continue
        img_id = ann["image_id"]
        img_ids_with_targets.add(img_id)
        annots_by_img.setdefault(img_id, []).append({
            "class_name": cat_name,
            "class_id":   TARGET_CLASSES[cat_name],
            "bbox":       ann["bbox"],   # COCO: [x, y, w, h]
        })

    # 只保留有目標物件的圖片
    valid_images = [
        id_to_info[i] for i in img_ids_with_targets
        if i in id_to_info
    ]

    print(f"  → 找到 {len(valid_images)} 張含車載目標的圖片")
    return valid_images, annots_by_img


def coco_bbox_to_yolo(bbox: list, img_w: int, img_h: int) -> list:
    """COCO [x, y, w, h]（絕對值）→ YOLO [cx, cy, w, h]（相對值）"""
    x, y, w, h = bbox
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    nw = w / img_w
    nh = h / img_h
    # 確保不超出邊界
    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    nw = max(0.001, min(1.0, nw))
    nh = max(0.001, min(1.0, nh))
    return [cx, cy, nw, nh]


def create_yolo_dataset(
    images: list,
    annots_by_img: dict,
    src_img_dir: Path,
    split: str,
    n: int,
) -> list:
    """
    從 COCO 樣本建立 YOLO 格式資料集。
    回傳實際建立的圖片路徑列表。
    """
    out_img_dir  = YOLO_DIR / split / "images"
    out_lbl_dir  = YOLO_DIR / split / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    selected = random.sample(images, min(n, len(images)))
    created  = []

    for img_info in tqdm(selected, desc=f"  建立 {split} 集"):
        fname    = img_info["file_name"]
        img_w    = img_info["width"]
        img_h    = img_info["height"]
        img_id   = img_info["id"]
        src_path = src_img_dir / fname
        dst_path = out_img_dir / fname

        if not src_path.exists():
            continue

        shutil.copy2(src_path, dst_path)

        # 寫 YOLO label
        lbl_path = out_lbl_dir / (Path(fname).stem + ".txt")
        lines = []
        for ann in annots_by_img.get(img_id, []):
            cx, cy, nw, nh = coco_bbox_to_yolo(ann["bbox"], img_w, img_h)
            lines.append(f"{ann['class_id']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        lbl_path.write_text("\n".join(lines))

        created.append(str(dst_path))

    print(f"  ✓ {split}: {len(created)} 張圖片")
    return created


def write_dataset_yaml() -> Path:
    """產生 Ultralytics YOLO 訓練用的 dataset.yaml"""
    yaml_path = YOLO_DIR / "dataset.yaml"
    names     = {v: k for k, v in TARGET_CLASSES.items()}
    names_str = "\n  ".join(f"{k}: {v}" for k, v in sorted(names.items()))
    content   = f"""# 自動產生的樣本資料集設定
path: {YOLO_DIR.resolve()}
train: train/images
val:   val/images

nc: {len(TARGET_CLASSES)}
names:
  {names_str}
"""
    yaml_path.write_text(content)
    print(f"  ✓ 寫入 dataset.yaml → {yaml_path}")
    return yaml_path


def prepare_calibration_images(train_images: list) -> None:
    """從訓練集抽取 N 張作為 INT8 量化校準圖"""
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    selected = random.sample(train_images, min(N_CALIB, len(train_images)))
    for src in selected:
        shutil.copy2(src, CALIB_DIR / Path(src).name)
    print(f"  ✓ 校準圖：{len(selected)} 張 → {CALIB_DIR}")


def use_ultralytics_sample() -> Path:
    """
    備用方案：如果 COCO 下載太慢，用 Ultralytics 內建樣本。
    這是一個極小的範例資料集，只是確保 pipeline 能跑通。
    """
    print("\n  使用 Ultralytics 內建樣本資料集（最快驗證方式）")
    from ultralytics.utils import DATASETS_DIR
    from ultralytics import settings

    # coco128 是 COCO 前 128 張，可直接用
    sample_yaml = DATASETS_DIR / "coco128.yaml"
    if not sample_yaml.exists():
        # 觸發自動下載（~7MB）
        import subprocess
        subprocess.run([
            sys.executable, "-c",
            "from ultralytics import YOLO; YOLO('yolov8n.pt').val(data='coco128.yaml', imgsz=640)"
        ], capture_output=True)

    # 複製校準圖
    img_dir = DATASETS_DIR / "coco128" / "images" / "train2017"
    if img_dir.exists():
        CALIB_DIR.mkdir(parents=True, exist_ok=True)
        imgs = list(img_dir.glob("*.jpg"))[:50]
        for img in imgs:
            shutil.copy2(img, CALIB_DIR / img.name)
        print(f"  ✓ 校準圖（來自 coco128）：{len(imgs)} 張")

    return sample_yaml


def main():
    print("\n" + "═" * 60)
    print("  車載樣本資料準備工具")
    print("═" * 60 + "\n")

    random.seed(42)

    # ── 方案 A：用 Ultralytics 內建 coco128（最快，推薦先跑） ──
    print("【方案 A】使用 Ultralytics coco128 內建樣本（~7MB，推薦）")
    try:
        dataset_yaml = use_ultralytics_sample()
        print(f"\n  ✅ 樣本資料就緒！")
        print(f"     dataset yaml : {dataset_yaml}")
        print(f"     校準圖目錄   : {CALIB_DIR}")
        print("\n  → 現在可以執行：python scripts/run_experiment.py")
        return
    except Exception as e:
        print(f"  ⚠ 方案 A 失敗（{e}），嘗試方案 B...")

    # ── 方案 B：從 COCO val2017 下載子集 ──
    print("\n【方案 B】從 COCO val2017 下載（~1GB，需要網路）")

    zip_dir = ROOT / "data" / "raw" / "_zips"
    zip_dir.mkdir(parents=True, exist_ok=True)

    # 下載標注（比圖片小很多）
    annot_zip = zip_dir / "annotations_trainval2017.zip"
    download_file(COCO_VAL_ANNOT_URL, annot_zip, "COCO annotations")

    annot_dir = COCO_DIR / "annotations"
    if not annot_dir.exists():
        extract_zip(annot_zip, COCO_DIR)

    annot_path = COCO_DIR / "annotations" / "instances_val2017.json"
    valid_images, annots_by_img = load_coco_annotations(annot_path)

    # 檢查是否已有圖片（避免重複下載 1GB）
    img_dir = COCO_DIR / "val2017"
    if not img_dir.exists() or len(list(img_dir.glob("*.jpg"))) < 100:
        img_zip = zip_dir / "val2017.zip"
        download_file(COCO_VAL_IMAGES_URL, img_zip, "COCO val2017 images (1GB)")
        extract_zip(img_zip, COCO_DIR)

    # 建立 YOLO 格式資料集
    print("\n  轉換為 YOLO 格式...")
    train_imgs = create_yolo_dataset(
        valid_images, annots_by_img, img_dir, "train", N_TRAIN)
    create_yolo_dataset(
        valid_images, annots_by_img, img_dir, "val",   N_VAL)

    yaml_path = write_dataset_yaml()
    prepare_calibration_images(train_imgs)

    print(f"\n  ✅ 資料集就緒！")
    print(f"     train  : {N_TRAIN} 張")
    print(f"     val    : {N_VAL} 張")
    print(f"     calib  : {N_CALIB} 張（INT8 量化用）")
    print(f"     yaml   : {yaml_path}")
    print("\n  → 現在可以執行：python scripts/run_experiment.py")


if __name__ == "__main__":
    main()
