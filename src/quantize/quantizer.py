# -*- coding: utf-8 -*-
"""
src/quantize/quantizer.py

模型量化流程：
  .pt (PyTorch)
    → .onnx (FP32)
    → .onnx (INT8, ONNX Runtime 靜態量化)
    → .trt  (TensorRT Engine，需 NVIDIA GPU)

設計原則：無 NVIDIA GPU 也能完成 ONNX INT8 量化，取得 benchmark 數據。
"""

import os
import sys
import time
import json
import shutil
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, Literal

import numpy as np
import onnx

ROOT = Path(__file__).parent.parent.parent


@dataclass
class QuantizeResult:
    """量化前後的效能對比，直接輸出成履歷數據"""
    precision:      str   # fp32 / fp16 / int8
    model_path:         str
    model_size_mb:      float
    latency_ms:         float
    fps:                float
    map50_drop:         float   # 相對 FP32 的 mAP 下降（%）
    throughput_gain: float  # 相對 FP32 的吞吐量提升（%）

    def print_summary(self) -> None:
        gain_str = f"+{self.throughput_gain:.1f}%" if self.throughput_gain > 0 else f"{self.throughput_gain:.1f}%"
        print(f"  [{self.precision.upper():5s}]  "
              f"大小: {self.model_size_mb:6.1f} MB  "
              f"延遲: {self.latency_ms:6.1f} ms  "
              f"FPS: {self.fps:6.1f}  "
              f"吞吐量: {gain_str}")


class ONNXExporter:
    """
    將 Ultralytics YOLOv8 .pt 模型匯出為 ONNX，並做 graph 最佳化。
    """

    def __init__(self, weights_path: str, img_size: int = 640):
        self.weights_path = Path(weights_path)
        self.img_size     = img_size

    def export(self, output_path: Optional[Path] = None) -> Path:
        """
        匯出 ONNX FP32 模型。

        Returns:
            匯出的 .onnx 路徑
        """
        from ultralytics import YOLO

        if output_path is None:
            output_path = ROOT / "models" / "quantized" / "model_fp32.onnx"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        print("\n  ── ONNX 匯出（FP32）────────────────────────────")
        print(f"  來源: {self.weights_path}")
        print(f"  目標: {output_path}")

        model = YOLO(str(self.weights_path))

        # Ultralytics 內建匯出（推薦方式，處理了所有後處理）
        result = model.export(
            format       = "onnx",
            imgsz        = self.img_size,
            opset        = 17,
            simplify     = True,
            dynamic      = False,   # 固定 batch=1，邊緣部署用
            half         = False,   # 先匯出 FP32，後面再量化
        )

        # Ultralytics 會把 onnx 存在 weights 同目錄
        exported_path = Path(str(self.weights_path).replace(".pt", ".onnx"))
        if exported_path.exists() and exported_path != output_path:
            shutil.copy2(exported_path, output_path)

        # 驗證 ONNX 圖
        model_onnx = onnx.load(str(output_path))
        onnx.checker.check_model(model_onnx)
        print(f"  ✓ ONNX 圖驗證通過")

        size_mb = output_path.stat().st_size / 1024 / 1024
        print(f"  ✓ 模型大小: {size_mb:.1f} MB")

        return output_path


class ONNXQuantizer:
    """
    ONNX Runtime 靜態量化（INT8）。
    不需要 GPU，跨平台，適合沒有 NVIDIA 硬體的環境。
    """

    def __init__(self, onnx_path: Path, calibration_dir: Path, img_size: int = 640):
        self.onnx_path       = onnx_path
        self.calibration_dir = calibration_dir
        self.img_size        = img_size

    def _build_calibration_reader(self):
        """建立校準資料讀取器（ONNX Runtime 格式）"""
        import onnxruntime
        from onnxruntime.quantization import CalibrationDataReader

        img_paths = list(self.calibration_dir.glob("*.jpg")) + \
                    list(self.calibration_dir.glob("*.png"))

        if len(img_paths) == 0:
            raise FileNotFoundError(
                f"校準目錄為空：{self.calibration_dir}\n"
                "請先執行 python scripts/download_sample_data.py"
            )

        print(f"  → 校準圖片：{len(img_paths)} 張")
        img_size = self.img_size

        class CarCalibrationReader(CalibrationDataReader):
            def __init__(self):
                import cv2
                self.images = []
                for p in img_paths[:200]:   # 最多 200 張
                    img = cv2.imread(str(p))
                    if img is None:
                        continue
                    img = cv2.resize(img, (img_size, img_size))
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = img.astype(np.float32) / 255.0
                    # YOLO 格式：[1, 3, H, W]
                    img = np.transpose(img, (2, 0, 1))[np.newaxis, ...]
                    self.images.append(img)
                self.idx = 0

            def get_next(self):
                if self.idx >= len(self.images):
                    return None
                data = {"images": self.images[self.idx]}
                self.idx += 1
                return data

        return CarCalibrationReader()

    def quantize_int8(self, output_path: Optional[Path] = None) -> Path:
        """
        執行 INT8 靜態量化。

        Returns:
            量化後的 .onnx 路徑
        """
        from onnxruntime.quantization import (
            quantize_static,
            QuantType,
            QuantFormat,
            CalibrationMethod,
        )

        if output_path is None:
            output_path = ROOT / "models" / "quantized" / "model_int8.onnx"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        print("\n  ── INT8 靜態量化（ONNX Runtime）──────────────────")
        print(f"  來源: {self.onnx_path}")
        print(f"  目標: {output_path}")

        calib_reader = self._build_calibration_reader()

        t_start = time.time()
        quantize_static(
            model_input         = str(self.onnx_path),
            model_output        = str(output_path),
            calibration_data_reader = calib_reader,
            quant_format        = QuantFormat.QDQ,       # QDQ 節點模式，相容性最好
            activation_type     = QuantType.QInt8,
            weight_type         = QuantType.QInt8,
            calibrate_method    = CalibrationMethod.Entropy,  # MinMax / Entropy / Percentile
            per_channel         = False,                 # True 效果更好但速度慢
            reduce_range        = False,
            extra_options       = {
                "CalibTensorRangeSymmetric": True,
                "CalibMovingAverage":        False,
            },
        )
        elapsed = time.time() - t_start

        # 驗證量化後模型
        model_int8 = onnx.load(str(output_path))
        onnx.checker.check_model(model_int8)

        size_mb = output_path.stat().st_size / 1024 / 1024
        print(f"  ✓ INT8 量化完成（耗時 {elapsed:.1f}s）")
        print(f"  ✓ 模型大小: {size_mb:.1f} MB")

        return output_path

    def quantize_fp16(self, output_path: Optional[Path] = None) -> Path:
        """
        FP16 量化（直接透過 Ultralytics 原生導出半精度，避免 ONNX 工具算子對齊 Bug）。
        在支援 FP16 的 GPU 上可獲得 ~2x 加速且幾乎無精度損失。
        """
        from ultralytics import YOLO
        import shutil

        if output_path is None:
            output_path = ROOT / "models" / "quantized" / "model_fp16.onnx"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        print("\n  ── FP16 量化（Ultralytics 原生半精度導出）─────────────────")
        
        # 🎯 核心修復：不要用 onnxconverter_common，直接拿微調後的 .pt 權重導出 half=True 的 ONNX
        # 尋找微調後的權重，如果找不到，就嘗試找本地的預訓練權重
        pt_weights = ROOT / "models" / "finetuned" / "quick_best.pt"
        if not pt_weights.exists():
            pt_weights = ROOT / "models" / "finetuned" / "full_best.pt"
        if not pt_weights.exists():
            # 回退機制：如果都找不到，就從預訓練模型路徑找
            pt_weights = ROOT / "models" / "pretrained" / "yolov8n.pt"
            
        print(f"  正在從權重來源導出 FP16: {pt_weights}")
        
        # 載入模型並直接導出 half=True
        model = YOLO(str(pt_weights))
        model.export(
            format= "onnx",
            imgsz=  self.img_size,
            opset=  17,
            simplify=True,
            dynamic= False,
            half=    True,   # 關鍵！由 YOLO 官方核心親自處理 FP16 圖優化
        )
        
        # Ultralytics 預設會把導出的 onnx 存在 .pt 同目錄下，我們把它搬移到目標目錄
        exported_onnx = Path(str(pt_weights).replace(".pt", ".onnx"))
        if exported_onnx.exists():
            if exported_onnx != output_path:
                shutil.move(str(exported_onnx), str(output_path))
        
        if not output_path.exists():
            raise FileNotFoundError(f"❌ FP16 ONNX 匯出失敗，找不到檔案: {output_path}")

        size_mb = output_path.stat().st_size / 1024 / 1024
        print(f"  ✓ FP16 原生半精度導出完成，模型大小: {size_mb:.1f} MB")
        return output_path


class TensorRTQuantizer:
    """
    TensorRT 量化（需要 NVIDIA GPU + TensorRT 安裝）。
    若環境不支援，自動跳過並提示安裝方式。
    """

    def __init__(self, onnx_path: Path, img_size: int = 640):
        self.onnx_path = onnx_path
        self.img_size  = img_size

    def _check_tensorrt(self) -> bool:
        try:
            import tensorrt as trt
            return True
        except ImportError:
            return False

    def build_engine(
        self,
        precision: Literal["fp32", "fp16", "int8"] = "int8",
        calibration_dir: Optional[Path] = None,
        output_path: Optional[Path] = None,
    ) -> Optional[Path]:
        """
        建立 TensorRT Engine。

        Returns:
            .trt engine 路徑，若不支援則回傳 None
        """
        if not self._check_tensorrt():
            print("\n  ⚠ TensorRT 未安裝，跳過 TRT Engine 建立")
            print("    安裝方式：https://developer.nvidia.com/tensorrt")
            print("    安裝後取消 requirements.txt 中的 tensorrt 行")
            return None

        import tensorrt as trt

        if output_path is None:
            output_path = ROOT / "models" / "quantized" / f"model_{precision}.trt"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"\n  ── TensorRT Engine 建立（{precision.upper()}）────────────")

        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

        with trt.Builder(TRT_LOGGER) as builder, \
             builder.create_network(
                 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
             ) as network, \
             trt.OnnxParser(network, TRT_LOGGER) as parser, \
             builder.create_builder_config() as config:

            # 設定最大 workspace（單位 bytes）
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 * 1024**3)  # 2GB

            # 精度設定
            if precision == "fp16":
                if not builder.platform_has_fast_fp16:
                    print("  ⚠ 此 GPU 不支援 FP16，退回 FP32")
                else:
                    config.set_flag(trt.BuilderFlag.FP16)

            elif precision == "int8":
                if not builder.platform_has_fast_int8:
                    print("  ⚠ 此 GPU 不支援 INT8，退回 FP16")
                    config.set_flag(trt.BuilderFlag.FP16)
                else:
                    config.set_flag(trt.BuilderFlag.INT8)
                    # INT8 校準器
                    if calibration_dir:
                        config.int8_calibrator = self._build_trt_calibrator(
                            calibration_dir, trt
                        )

            # 解析 ONNX
            with open(self.onnx_path, "rb") as f:
                if not parser.parse(f.read()):
                    for i in range(parser.num_errors):
                        print(f"  ✗ ONNX 解析錯誤: {parser.get_error(i)}")
                    raise RuntimeError("ONNX 解析失敗")

            # 建立 Engine
            print("  → 建立 Engine（可能需要幾分鐘）...")
            t_start = time.time()
            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise RuntimeError("TRT Engine 建立失敗")

            with open(output_path, "wb") as f:
                f.write(serialized)

            elapsed = time.time() - t_start
            size_mb = output_path.stat().st_size / 1024 / 1024
            print(f"  ✓ TRT Engine 建立完成（{elapsed:.1f}s）")
            print(f"  ✓ Engine 大小: {size_mb:.1f} MB")
            return output_path

    def _build_trt_calibrator(self, calib_dir: Path, trt):
        """INT8 校準器（EntropyCalibrator2）"""
        import cv2

        class EntropyCalibrator(trt.IInt8EntropyCalibrator2):
            def __init__(self, img_dir, img_size, batch_size=1):
                super().__init__()
                self.img_paths = list(img_dir.glob("*.jpg"))[:200]
                self.img_size  = img_size
                self.batch_size = batch_size
                self.idx       = 0
                self.cache_file = str(img_dir / "trt_calib.cache")

                import pycuda.driver as cuda
                import pycuda.autoinit
                nbytes = batch_size * 3 * img_size * img_size * 4
                self.device_input = cuda.mem_alloc(nbytes)

            def get_batch_size(self):
                return self.batch_size

            def get_batch(self, names):
                if self.idx >= len(self.img_paths):
                    return None
                imgs = []
                for i in range(self.batch_size):
                    if self.idx + i >= len(self.img_paths):
                        break
                    img = cv2.imread(str(self.img_paths[self.idx + i]))
                    img = cv2.resize(img, (self.img_size, self.img_size))
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = img.astype(np.float32) / 255.0
                    imgs.append(np.transpose(img, (2, 0, 1)))
                batch = np.stack(imgs)[np.newaxis, ...]
                import pycuda.driver as cuda
                cuda.memcpy_htod(self.device_input, np.ascontiguousarray(batch))
                self.idx += self.batch_size
                return [self.device_input]

            def read_calibration_cache(self):
                if os.path.exists(self.cache_file):
                    with open(self.cache_file, "rb") as f:
                        return f.read()
                return None

            def write_calibration_cache(self, cache):
                with open(self.cache_file, "wb") as f:
                    f.write(cache)

        return EntropyCalibrator(calib_dir, self.img_size)