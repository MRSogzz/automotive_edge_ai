# -*- coding: utf-8 -*-
#!/usr/bin/env python3
"""
scripts/run_experiment.py

一鍵執行完整 pipeline。

使用方式：
  python scripts/run_experiment.py               # quick mode（預設）
  python scripts/run_experiment.py --mode quick  # 100 張樣本，驗流程
  python scripts/run_experiment.py --mode full   # 完整訓練

Pipeline 步驟：
  1. 訓練 YOLOv8n（或載入已有權重）
  2. 匯出 ONNX FP32
  3. 量化 → FP16、INT8
  4. Benchmark（延遲 / FPS / 大小）
  5. 產生圖表與報告
"""

import sys
import json
import time
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from rich.console import Console
from rich.panel   import Panel
from rich.table   import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

console = Console()


def parse_args():
    parser = argparse.ArgumentParser(description="車載邊緣 AI 實驗 Pipeline")
    parser.add_argument(
        "--mode", choices=["quick", "full"], default="quick",
        help="quick: 小樣本驗流程 | full: 正式訓練（需大資料集）"
    )
    parser.add_argument(
        "--skip-train", action="store_true",
        help="跳過訓練（使用已有的 finetuned 模型）"
    )
    parser.add_argument(
        "--skip-quant", action="store_true",
        help="跳過量化（只做訓練和 benchmark）"
    )
    parser.add_argument(
        "--weights", type=str, default=None,
        help="指定已有的 .pt 模型路徑，跳過訓練直接量化"
    )
    return parser.parse_args()


def step_banner(step: int, total: int, title: str) -> None:
    console.print(f"\n[bold cyan]Step {step}/{total}[/bold cyan] — {title}")


def check_environment() -> dict:
    """檢查環境，回傳可用功能清單"""
    import importlib
    env = {
        "torch":       False,
        "cuda":        False,
        "onnx":        False,
        "onnxruntime": False,
        "tensorrt":    False,
        "wandb":       False,
    }
    checks = {
        "torch":       lambda: __import__("torch").__version__,
        "onnx":        lambda: __import__("onnx").__version__,
        "onnxruntime": lambda: __import__("onnxruntime").__version__,
        "tensorrt":    lambda: __import__("tensorrt").__version__,
        "wandb":       lambda: __import__("wandb").__version__,
    }
    for lib, fn in checks.items():
        try:
            ver = fn()
            env[lib] = ver
        except ImportError:
            pass

    if env["torch"]:
        try:
            import torch
            if torch.cuda.is_available():
                env["cuda"] = torch.cuda.get_device_name(0)
        except Exception:
            pass

    return env


def print_env_table(env: dict) -> None:
    table = Table(title="環境檢查", show_header=True, header_style="bold magenta")
    table.add_column("套件", style="dim")
    table.add_column("狀態")
    table.add_column("備註")

    rows = [
        ("PyTorch",       env["torch"],       "訓練框架"),
        ("CUDA GPU",      env["cuda"],        "GPU 加速，無則用 CPU"),
        ("ONNX",          env["onnx"],        "模型匯出"),
        ("ONNX Runtime",  env["onnxruntime"], "量化與推論"),
        ("TensorRT",      env["tensorrt"],    "NVIDIA 專屬最佳化（選配）"),
        ("Weights&Biases",env["wandb"],       "實驗追蹤（選配）"),
    ]
    for name, val, note in rows:
        status = f"[green]✓ {val}[/green]" if val else "[red]✗ 未安裝[/red]"
        table.add_row(name, status, f"[dim]{note}[/dim]")

    console.print(table)

    if not env["torch"]:
        console.print("[red]✗ 請先安裝 PyTorch：pip install -r requirements.txt[/red]")
        sys.exit(1)
    if not env["cuda"]:
        console.print(
            "[yellow]⚠ 未偵測到 CUDA GPU。將使用 CPU 模式（速度較慢，但流程完全相同）[/yellow]\n"
            "[dim]  推薦雲端替代：Google Colab / Kaggle Notebooks（免費 T4 GPU）[/dim]"
        )


def run_pipeline(args) -> None:
    total_t0 = time.time()

    console.print(Panel(
        f"[bold]車載邊緣 AI 感知系統 — 實驗 Pipeline[/bold]\n"
        f"模式: [cyan]{args.mode.upper()}[/cyan]  |  "
        f"跳過訓練: {'是' if args.skip_train else '否'}  |  "
        f"跳過量化: {'是' if args.skip_quant else '否'}",
        expand=False
    ))

    # ── 環境檢查 ──────────────────────────────────────────────
    console.print("\n[bold]環境檢查[/bold]")
    env = check_environment()
    print_env_table(env)

    # ── 路徑設定 ──────────────────────────────────────────────
    finetuned_path = ROOT / "models" / "finetuned" / f"{args.mode}_best.pt"
    fp32_onnx      = ROOT / "models" / "quantized" / "model_fp32.onnx"
    fp16_onnx      = ROOT / "models" / "quantized" / "model_fp16.onnx"
    int8_onnx      = ROOT / "models" / "quantized" / "model_int8.onnx"
    calib_dir      = ROOT / "data" / "calibration"
    benchmark_json = ROOT / "benchmarks" / "precision_comparison.json"

    total_steps = 5 if not args.skip_quant else 3
    current_step = 0

    # ══════════════════════════════════════════════════════════
    # Step 1：訓練
    # ══════════════════════════════════════════════════════════
    current_step += 1
    step_banner(current_step, total_steps, "模型訓練 / 載入")

    if args.weights:
        # 使用者指定外部權重
        finetuned_path = Path(args.weights)
        console.print(f"  使用指定模型：{finetuned_path}")
    elif args.skip_train and finetuned_path.exists():
        console.print(f"  [yellow]跳過訓練，使用既有模型：{finetuned_path}[/yellow]")
    else:
        if args.skip_train:
            console.print(f"  [yellow]指定跳過訓練但找不到既有模型，將重新訓練[/yellow]")

        from src.train.trainer import AutomotiveTrainer
        trainer     = AutomotiveTrainer()
        train_result = trainer.train(mode=args.mode)
        finetuned_path = Path(train_result.weights_path)

        console.print(
            f"\n  [green]✓ 訓練完成[/green]  "
            f"mAP50: {train_result.best_map50:.4f}  |  "
            f"時間: {train_result.train_time_sec / 60:.1f} 分"
        )

    if not finetuned_path.exists():
        console.print(f"[red]✗ 找不到模型權重：{finetuned_path}[/red]")
        console.print("  請先執行 python scripts/download_sample_data.py，或移除 --skip-train")
        sys.exit(1)

    # ══════════════════════════════════════════════════════════
    # Step 2：ONNX 匯出
    # ══════════════════════════════════════════════════════════
    current_step += 1
    step_banner(current_step, total_steps, "ONNX FP32 匯出")

    from src.quantize.quantizer import ONNXExporter
    exporter = ONNXExporter(str(finetuned_path))
    fp32_onnx = exporter.export(fp32_onnx)
    console.print(f"  [green]✓ ONNX 匯出完成[/green]  大小: {fp32_onnx.stat().st_size/1024/1024:.1f} MB")

    if args.skip_quant:
        console.print("\n  [yellow]跳過量化步驟[/yellow]")
        _run_benchmark_only(fp32_onnx, benchmark_json, env)
        _finalize(total_t0, benchmark_json)
        return

    # ══════════════════════════════════════════════════════════
    # Step 3：量化（FP16 + INT8）
    # ══════════════════════════════════════════════════════════
    current_step += 1
    step_banner(current_step, total_steps, "模型量化")

    from src.quantize.quantizer import ONNXQuantizer, TensorRTQuantizer
    quantizer = ONNXQuantizer(fp32_onnx, calib_dir)

    # FP16（快，幾乎無精度損失）
    try:
        fp16_onnx = quantizer.quantize_fp16(fp16_onnx)
        console.print(f"  [green]✓ FP16[/green]  大小: {fp16_onnx.stat().st_size/1024/1024:.1f} MB")
    except ImportError:
        console.print("  [yellow]⚠ FP16 量化需要 onnxconverter-common：pip install onnxconverter-common[/yellow]")
        fp16_onnx = None

    # INT8（效果最明顯，需要校準圖）
    if not calib_dir.exists() or len(list(calib_dir.glob("*.jpg"))) == 0:
        console.print(
            "  [yellow]⚠ 校準圖片目錄為空，跳過 INT8 量化[/yellow]\n"
            "    執行 python scripts/download_sample_data.py 後重試"
        )
        int8_onnx = None
    else:
        try:
            int8_onnx = quantizer.quantize_int8(int8_onnx)
            console.print(f"  [green]✓ INT8[/green]  大小: {int8_onnx.stat().st_size/1024/1024:.1f} MB")
        except Exception as e:
            console.print(f"  [red]✗ INT8 量化失敗：{e}[/red]")
            int8_onnx = None

    # TensorRT（選配）
    if env["tensorrt"]:
        trt_quantizer = TensorRTQuantizer(fp32_onnx)
        trt_path = trt_quantizer.build_engine("int8", calib_dir)
        if trt_path:
            console.print(f"  [green]✓ TRT INT8[/green]  大小: {trt_path.stat().st_size/1024/1024:.1f} MB")
    else:
        console.print("  [dim]  TensorRT 未安裝，跳過 TRT Engine（ONNX Runtime benchmark 仍然有效）[/dim]")

    # ══════════════════════════════════════════════════════════
    # Step 4：Benchmark
    # ══════════════════════════════════════════════════════════
    current_step += 1
    step_banner(current_step, total_steps, "效能 Benchmark")

    from src.deploy.benchmarker import ModelBenchmarker, BenchmarkReport
    benchmarker = ModelBenchmarker(
        img_size       = 640,
        warmup_runs    = 10,
        benchmark_runs = 50,   # quick 模式少跑一些
    )
    report = BenchmarkReport()

    # FP32 基準
    m_fp32 = benchmarker.benchmark_onnx(fp32_onnx, "fp32")
    report.add(m_fp32)

    # FP16
    if fp16_onnx and fp16_onnx.exists():
        m_fp16 = benchmarker.benchmark_onnx(fp16_onnx, "fp16")
        report.add(m_fp16)

    # INT8
    if int8_onnx and int8_onnx.exists():
        m_int8 = benchmarker.benchmark_onnx(int8_onnx, "int8")
        report.add(m_int8)

    report.print_comparison_table()
    report.save(benchmark_json)

    # ══════════════════════════════════════════════════════════
    # Step 5：產生圖表
    # ══════════════════════════════════════════════════════════
    current_step += 1
    step_banner(current_step, total_steps, "產生圖表與報告")

    from src.utils.visualize import plot_benchmark_comparison, plot_training_curves

    # Benchmark 對比圖
    if benchmark_json.exists():
        plot_benchmark_comparison(benchmark_json)

    # 訓練曲線
    runs_dir = ROOT / "runs" / "train" / f"{args.mode}_exp"
    if runs_dir.exists():
        plot_training_curves(runs_dir)

    _finalize(total_t0, benchmark_json)


def _run_benchmark_only(fp32_onnx: Path, benchmark_json: Path, env: dict) -> None:
    """只做 FP32 benchmark（跳過量化時使用）"""
    from src.deploy.benchmarker import ModelBenchmarker, BenchmarkReport
    benchmarker = ModelBenchmarker()
    report      = BenchmarkReport()
    m_fp32      = benchmarker.benchmark_onnx(fp32_onnx, "fp32")
    report.add(m_fp32)
    report.print_comparison_table()
    report.save(benchmark_json)


def _finalize(total_t0: float, benchmark_json: Path) -> None:
    elapsed = time.time() - total_t0
    console.print(Panel(
        f"[bold green]✅ Pipeline 完成！[/bold green]\n\n"
        f"總耗時：[cyan]{elapsed/60:.1f} 分鐘[/cyan]\n\n"
        f"輸出檔案：\n"
        f"  模型      → models/quantized/\n"
        f"  Benchmark → {benchmark_json}\n"
        f"  圖表      → results/\n\n"
        f"[bold]下一步：[/bold]\n"
        f"  確認流程正確後，修改 configs/experiment.yaml\n"
        f"  將 mode 改為 full，並準備完整資料集。",
        expand=False,
        border_style="green",
    ))


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
