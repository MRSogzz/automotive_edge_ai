# -*- coding: utf-8 -*-
"""
src/deploy/benchmarker.py

推論 Benchmark 工具：
- 測量延遲（Latency）、FPS、吞吐量
- 比較 FP32 / FP16 / INT8 量化前後的效能
- 輸出可直接放進履歷的數字
"""

import time
import json
import statistics
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, Literal

import numpy as np
import cv2

ROOT = Path(__file__).parent.parent.parent


@dataclass
class BenchmarkMetrics:
    """單一精度的效能指標"""
    precision:          str
    model_path:         str
    model_size_mb:      float
    warmup_runs:        int
    benchmark_runs:     int
    # 延遲（ms）
    latency_mean_ms:    float
    latency_p50_ms:     float
    latency_p95_ms:     float
    latency_p99_ms:     float
    latency_std_ms:     float
    # 吞吐量
    fps_mean:           float
    fps_p95:            float
    # 記憶體（若可取得）
    gpu_memory_mb:      float = 0.0
    cpu_memory_mb:      float = 0.0

    def to_resume_line(self, baseline: Optional["BenchmarkMetrics"] = None) -> str:
        """
        產生可直接放進履歷的描述文字。
        baseline: FP32 基準，用於計算提升百分比
        """
        if baseline:
            latency_improvement = (
                (baseline.latency_mean_ms - self.latency_mean_ms)
                / baseline.latency_mean_ms * 100
            )
            throughput_gain = (
                (self.fps_mean - baseline.fps_mean)
                / baseline.fps_mean * 100
            )
            size_reduction = (
                (baseline.model_size_mb - self.model_size_mb)
                / baseline.model_size_mb * 100
            )
            return (
                f"透過 {self.precision.upper()} 量化，延遲從 "
                f"{baseline.latency_mean_ms:.1f} ms 降至 {self.latency_mean_ms:.1f} ms "
                f"（降低 {latency_improvement:.0f}%），"
                f"FPS 從 {baseline.fps_mean:.0f} 提升至 {self.fps_mean:.0f} "
                f"（提升 {throughput_gain:.0f}%），"
                f"模型大小壓縮 {size_reduction:.0f}%"
            )
        return (
            f"{self.precision.upper()}: "
            f"延遲 {self.latency_mean_ms:.1f} ms (P95: {self.latency_p95_ms:.1f} ms), "
            f"FPS {self.fps_mean:.1f}, "
            f"大小 {self.model_size_mb:.1f} MB"
        )


class ModelBenchmarker:
    """
    統一的模型推論 Benchmark 工具。
    支援 ONNX Runtime（CPU/GPU）和 TensorRT。
    """

    def __init__(
        self,
        img_size: int = 640,
        warmup_runs: int = 10,
        benchmark_runs: int = 100,
    ):
        self.img_size       = img_size
        self.warmup_runs    = warmup_runs
        self.benchmark_runs = benchmark_runs
        self._dummy_input   = self._create_dummy_input()

    def _create_dummy_input(self) -> np.ndarray:
        """建立符合 YOLO 輸入格式的假圖片"""
        return np.random.rand(1, 3, self.img_size, self.img_size).astype(np.float32)

    def _get_model_size_mb(self, model_path: Path) -> float:
        return model_path.stat().st_size / 1024 / 1024

    def benchmark_onnx(
        self,
        onnx_path: Path,
        precision: str = "fp32",
        providers: Optional[list] = None,
    ) -> BenchmarkMetrics:
        """
        使用 ONNX Runtime 做 benchmark。

        Args:
            onnx_path:  .onnx 模型路徑
            precision:  "fp32" | "fp16" | "int8"
            providers:  ["CUDAExecutionProvider", "CPUExecutionProvider"]
                        None 時自動選擇（有 GPU 優先用 GPU）
        """
        import onnxruntime as ort

        print(f"\n  ── Benchmark [{precision.upper()}] ─────────────────────")
        print(f"  模型: {onnx_path.name}")

        # 自動選擇執行後端
        if providers is None:
            available = ort.get_available_providers()
            if "CUDAExecutionProvider" in available:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                print(f"  後端: CUDA GPU")
            elif "TensorrtExecutionProvider" in available:
                providers = ["TensorrtExecutionProvider", "CPUExecutionProvider"]
                print(f"  後端: TensorRT")
            else:
                providers = ["CPUExecutionProvider"]
                print(f"  後端: CPU（注意：CPU benchmark 僅供流程驗證，邊緣設備數字不同）")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 4

        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=providers,
        )

        input_name = session.get_inputs()[0].name

        # ── Warmup ───────────────────────────────────────
        print(f"  Warmup: {self.warmup_runs} 次...", end="", flush=True)
        for _ in range(self.warmup_runs):
            session.run(None, {input_name: self._dummy_input})
        print(" 完成")

        # ── Benchmark ────────────────────────────────────
        print(f"  量測: {self.benchmark_runs} 次...", end="", flush=True)
        latencies = []
        for _ in range(self.benchmark_runs):
            t0 = time.perf_counter()
            session.run(None, {input_name: self._dummy_input})
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000)   # 轉為 ms
        print(" 完成")

        return self._compute_metrics(latencies, onnx_path, precision)

    def benchmark_tensorrt(
        self,
        engine_path: Path,
        precision: str = "int8",
    ) -> Optional[BenchmarkMetrics]:
        """TensorRT Engine benchmark（需 NVIDIA GPU + TRT）"""
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit
        except ImportError:
            print("  ⚠ TensorRT / pycuda 未安裝，跳過 TRT benchmark")
            return None

        print(f"\n  ── TensorRT Benchmark [{precision.upper()}] ──────────────")

        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        runtime    = trt.Runtime(TRT_LOGGER)

        with open(engine_path, "rb") as f:
            engine = runtime.deserialize_cuda_engine(f.read())

        context = engine.create_execution_context()

        # 分配 GPU 記憶體
        h_input  = np.ascontiguousarray(self._dummy_input)
        h_output = np.empty((1, 84, 8400), dtype=np.float32)  # YOLOv8 輸出形狀

        d_input  = cuda.mem_alloc(h_input.nbytes)
        d_output = cuda.mem_alloc(h_output.nbytes)
        stream   = cuda.Stream()

        def run_inference():
            cuda.memcpy_htod_async(d_input, h_input, stream)
            context.execute_async_v2(
                bindings=[int(d_input), int(d_output)],
                stream_handle=stream.handle
            )
            cuda.memcpy_dtoh_async(h_output, d_output, stream)
            stream.synchronize()

        # Warmup
        print(f"  Warmup: {self.warmup_runs} 次...", end="", flush=True)
        for _ in range(self.warmup_runs):
            run_inference()
        print(" 完成")

        # Benchmark
        print(f"  量測: {self.benchmark_runs} 次...", end="", flush=True)
        latencies = []
        for _ in range(self.benchmark_runs):
            t0 = time.perf_counter()
            run_inference()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000)
        print(" 完成")

        return self._compute_metrics(latencies, engine_path, precision)

    def _compute_metrics(
        self,
        latencies: list[float],
        model_path: Path,
        precision: str,
    ) -> BenchmarkMetrics:
        """計算延遲統計與 FPS"""
        sorted_lat = sorted(latencies)
        n          = len(sorted_lat)

        mean_lat = statistics.mean(latencies)
        std_lat  = statistics.stdev(latencies) if len(latencies) > 1 else 0.0
        p50_lat  = sorted_lat[int(n * 0.50)]
        p95_lat  = sorted_lat[int(n * 0.95)]
        p99_lat  = sorted_lat[int(n * 0.99)]

        fps_mean = 1000.0 / mean_lat
        fps_p95  = 1000.0 / p95_lat   # 最差 5% 情況下的 FPS（保守估計）

        metrics = BenchmarkMetrics(
            precision        = precision,
            model_path       = str(model_path),
            model_size_mb    = self._get_model_size_mb(model_path),
            warmup_runs      = self.warmup_runs,
            benchmark_runs   = self.benchmark_runs,
            latency_mean_ms  = round(mean_lat, 2),
            latency_p50_ms   = round(p50_lat, 2),
            latency_p95_ms   = round(p95_lat, 2),
            latency_p99_ms   = round(p99_lat, 2),
            latency_std_ms   = round(std_lat, 2),
            fps_mean         = round(fps_mean, 1),
            fps_p95          = round(fps_p95, 1),
        )

        # 印出結果
        print(f"\n  結果：")
        print(f"    延遲（均值）: {metrics.latency_mean_ms:.1f} ms")
        print(f"    延遲（P95） : {metrics.latency_p95_ms:.1f} ms")
        print(f"    延遲（P99） : {metrics.latency_p99_ms:.1f} ms")
        print(f"    FPS（均值） : {metrics.fps_mean:.1f}")
        print(f"    FPS（P95）  : {metrics.fps_p95:.1f}")
        print(f"    模型大小   : {metrics.model_size_mb:.1f} MB")

        return metrics


class BenchmarkReport:
    """
    彙整所有精度的 benchmark 結果，產生對比報告。
    """

    def __init__(self):
        self.results: dict[str, BenchmarkMetrics] = {}

    def add(self, metrics: BenchmarkMetrics) -> None:
        self.results[metrics.precision] = metrics

    def print_comparison_table(self) -> None:
        """印出對比表格"""
        if not self.results:
            print("  尚無 benchmark 結果")
            return

        fp32 = self.results.get("fp32")

        print("\n" + "═" * 70)
        print("  量化效能對比報告")
        print("═" * 70)
        print(f"  {'精度':6} {'大小(MB)':>10} {'延遲(ms)':>10} {'P95(ms)':>9} {'FPS':>8} {'大小壓縮':>10} {'加速比':>8}")
        print("  " + "─" * 65)

        for prec in ["fp32", "fp16", "int8"]:
            m = self.results.get(prec)
            if m is None:
                continue
            if fp32 and prec != "fp32":
                size_r   = f"-{(fp32.model_size_mb - m.model_size_mb) / fp32.model_size_mb * 100:.0f}%"
                speedup  = f"{fp32.latency_mean_ms / m.latency_mean_ms:.1f}x"
            else:
                size_r  = "baseline"
                speedup = "1.0x"

            print(f"  {prec.upper():6} {m.model_size_mb:>10.1f} {m.latency_mean_ms:>10.1f} "
                  f"{m.latency_p95_ms:>9.1f} {m.fps_mean:>8.1f} {size_r:>10} {speedup:>8}")

        print("═" * 70)

        # 履歷描述
        if fp32 and "int8" in self.results:
            print("\n  ── 履歷描述建議 ──────────────────────────────────")
            print("  " + self.results["int8"].to_resume_line(fp32))
            print()

    def save(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        data = {k: asdict(v) for k, v in self.results.items()}
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"  ✓ Benchmark 報告儲存 → {out_path}")
