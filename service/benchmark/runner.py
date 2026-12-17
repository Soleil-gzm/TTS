"""benchmark runner：CLI 入口，三阶段计时，warmup 支持。

用法：
    cd /home/zimeng/work/projects/TTS/service/benchmark
    python runner.py --model wav2vec2 --window 4.0 --limit 500
    python runner.py --model ishiki --window 4.0 --limit 500
    python runner.py --model wav2vec2 --window 2.0 --limit 500 --warmup 3

每次运行的日志自动保存到 logs/benchmark/<timestamp>_<model>_win<window>/
"""
import argparse
import sys
import time
from pathlib import Path

# 让 benchmark 能 import service 下的模块
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from predictor import load_wav_segment_raw, preprocess
from unified_predict import predict
from benchmark.manifest_loader import load_all_samples, BenchmarkSample
from benchmark.log_writer import LogWriter


def get_adapter(model_name: str):
    """根据模型名加载适配器。"""
    if model_name == "wav2vec2":
        from adapters.wav2vec2_base import Wav2Vec2BaseAdapter
        adapter = Wav2Vec2BaseAdapter()
        adapter.load()
        return adapter
    elif model_name == "ishiki":
        from adapters.ishiki_deepfake import IshikiDeepfakeAdapter
        adapter = IshikiDeepfakeAdapter()
        adapter.load()
        return adapter
    else:
        raise ValueError(f"未知模型: {model_name}，可选: wav2vec2 / ishiki")


def run_benchmark(
    model_name: str,
    window_sec: float,
    limit: int | None = None,
    category: str = "both",
    warmup: int = 3,
    notes: str = "",
    shuffle: bool = False,
    seed: int = 42,
):
    """执行一次完整的 benchmark 运行。"""
    # ---- 1. 加载模型 ----
    print(f"加载模型: {model_name}")
    adapter = get_adapter(model_name)
    print(f"模型加载完成: {adapter.name}")

    # ---- 2. 加载样本 ----
    samples = load_all_samples(
        category=category, limit=limit, shuffle=shuffle, seed=seed)
    print(f"加载样本: {len(samples)} 条 (category={category}, limit={limit}, shuffle={shuffle})")

    # ---- 3. 创建日志写入器 ----
    log_writer = LogWriter(
        model_name=adapter.name,
        window_sec=window_sec,
        model_dir=getattr(adapter, "model_dir", ""),
        device=getattr(adapter, "device", "unknown"),
        manifest_paths=[
            "dataset/data_left_no_ring/manifest_fake_webrtcvad.jsonl",
            "dataset/data_left_no_ring/manifest_real_webrtcvad.jsonl",
        ],
        notes=notes,
    )

    # ---- 4. warmup：跑 N 条消化 GPU 首次开销，不进日志 ----
    if warmup > 0 and len(samples) > warmup:
        print(f"warmup: 跑 {warmup} 条（不进日志）...")
        warmup_samples = samples[:warmup]
        for s in warmup_samples:
            try:
                raw, sr, _ = load_wav_segment_raw(s.wav_path, s.start_sec, window_sec)
                wav = preprocess(raw, sr)
                predict(wav, adapter)
            except Exception as e:
                print(f"  warmup 跳过 {s.file_name}: {e}")
        # warmup 后重新从 warmup 之后开始
        samples = samples[warmup:]
        print(f"warmup 完成，正式跑 {len(samples)} 条")

    # ---- 5. 正式计时跑 ----
    logged_samples = []
    errors = 0

    for idx, s in enumerate(samples):
        try:
            # 边界检查（不静默通过）
            warning = s.validate(window_sec)

            # 阶段1：加载（读文件 + seek）
            t0 = time.perf_counter()
            raw, sr, actual_window_sec = load_wav_segment_raw(
                s.wav_path, s.start_sec, window_sec)
            t1 = time.perf_counter()

            # 阶段2：预处理（立体声→单声道、重采样、DC去除）
            wav = preprocess(raw, sr)
            t2 = time.perf_counter()

            # 阶段3：推理
            result = predict(wav, adapter)
            t3 = time.perf_counter()

            # 组装日志
            entry = {
                "idx": idx,
                "file_name": s.file_name,
                "gt_label": s.category,
                "start_sec": s.start_sec,
                "requested_window_sec": window_sec,
                "actual_window_sec": round(actual_window_sec, 3),
                "t_load_ms": round((t1 - t0) * 1000, 2),
                "t_preprocess_ms": round((t2 - t1) * 1000, 2),
                "t_infer_ms": round((t3 - t2) * 1000, 2),
                "t_total_ms": round((t3 - t0) * 1000, 2),
                "fake_prob": result.fake_prob,
                "pred_label": "fake" if result.is_fake else "real",
                "correct": ("fake" if result.is_fake else "real") == s.category,
                "warning": warning,
            }
            log_writer.write_sample(entry)
            logged_samples.append(entry)

        except Exception as e:
            errors += 1
            entry = {
                "idx": idx,
                "file_name": s.file_name,
                "gt_label": s.category,
                "error": str(e),
            }
            log_writer.write_sample(entry)
            print(f"  [ERROR] {s.file_name}: {e}")

        # 进度提示
        if (idx + 1) % 100 == 0:
            elapsed = time.perf_counter() - t0 if idx > 0 else 0
            print(f"  进度: {idx + 1}/{len(samples)} (errors={errors})")

    # ---- 6. 收尾：写 summary ----
    fake_count = sum(1 for s in logged_samples if s.get("gt_label") == "fake")
    real_count = sum(1 for s in logged_samples if s.get("gt_label") == "real")
    log_writer.finalize(
        samples=logged_samples,
        num_samples=len(logged_samples),
        fake_count=fake_count,
        real_count=real_count,
    )

    return log_writer.run_dir


def main():
    parser = argparse.ArgumentParser(description="TTS fake detection benchmark")
    parser.add_argument("--model", required=True,
                        choices=["wav2vec2", "ishiki"],
                        help="选择推理模型")
    parser.add_argument("--window", type=float, default=4.0,
                        help="窗口长度（秒），从 manifest 的 start_sec 开始截取")
    parser.add_argument("--limit", type=int, default=None,
                        help="每个类别最多跑多少条（None=全部）")
    parser.add_argument("--category", type=str, default="both",
                        choices=["fake", "real", "both"],
                        help="跑哪个类别")
    parser.add_argument("--warmup", type=int, default=3,
                        help="warmup 条数（消化 GPU 首次开销，不进日志）")
    parser.add_argument("--shuffle", action="store_true",
                        help="随机打乱样本顺序（默认按 manifest 顺序）")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子（配合 --shuffle，保证可复现）")
    parser.add_argument("--notes", type=str, default="",
                        help="备注，会写入 run_meta.json")
    args = parser.parse_args()

    run_benchmark(
        model_name=args.model,
        window_sec=args.window,
        limit=args.limit,
        category=args.category,
        warmup=args.warmup,
        notes=args.notes,
        shuffle=args.shuffle,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
