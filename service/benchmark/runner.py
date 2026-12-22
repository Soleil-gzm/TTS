"""benchmark runner：CLI 入口，三阶段计时，warmup 支持。

用法：
    cd /home/zimeng/work/projects/TTS/service/benchmark

    # 用默认配置（configs/benchmark_config_finetuned.yaml）跑
    python runner.py

    # 用另一份配置跑：baseline = 预训练对照组
    python runner.py --config configs/benchmark_config_baseline.yaml

    # CLI 临时覆盖（优先级高于 yaml，适合快速扫参）
    python runner.py --window 2.0 --limit 200
    python runner.py --model ishiki --warmup 5

    # 只看解析后的生效配置，不跑
    python runner.py --print-config

每次运行的日志自动保存到 logs/benchmark/<timestamp>_<model>_win<window>/
"""
import argparse
import sys
import time
from pathlib import Path

# 让 benchmark 能 import service 下的模块
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from audio_io import load_wav_segment_raw, preprocess
from unified_predict import predict
from benchmark.config_loader import BenchmarkConfig, load_config
from benchmark.manifest_loader import load_all_samples, load_window_manifest
from benchmark.log_writer import LogWriter


def get_adapter(model_name: str, model_dir: str | None = None):
    """根据模型名加载适配器；model_dir 来自 yaml / CLI。

    model_dir 为 None 时退回适配器内置默认目录（仅兼容旧配置），
    正常情况下应由配置显式指定，避免"跑了半天其实测的是另一份权重"。
    """
    if model_name == "wav2vec2":
        from adapters.wav2vec2_base import Wav2Vec2BaseAdapter
        adapter = (Wav2Vec2BaseAdapter() if model_dir is None
                   else Wav2Vec2BaseAdapter(model_dir=model_dir))
        adapter.load()
        return adapter
    elif model_name == "ishiki":
        from adapters.ishiki_deepfake import IshikiDeepfakeAdapter
        adapter = (IshikiDeepfakeAdapter() if model_dir is None
                   else IshikiDeepfakeAdapter(model_dir=model_dir))
        adapter.load()
        return adapter
    else:
        raise ValueError(f"未知模型: {model_name}，可选: wav2vec2 / ishiki")


def run_benchmark(cfg: BenchmarkConfig):
    """执行一次完整的 benchmark 运行。"""
    # ---- 1. 加载模型 ----
    print(f"加载模型: {cfg.model} (model_dir={cfg.model_dir or '适配器默认'})")
    adapter = get_adapter(cfg.model, cfg.model_dir)
    print(f"模型加载完成: {adapter.name} | 实际目录: {adapter.model_dir}")

    # ---- 2. 加载样本（按 mode 分流）----
    if cfg.mode == "windows":
        samples = load_window_manifest(
            windows_jsonl=cfg.windows_jsonl,
            data_root=cfg.data_root,
            category=cfg.category,
            limit=cfg.limit,
        )
        # 方案 A：CLI 若显式传了 --window，与 jsonl 窗长不一致就报错
        if cfg.window_sec is not None and samples:
            sample_win = samples[0].window_len
            if abs(sample_win - cfg.window_sec) > 1e-3:
                raise ValueError(
                    f"windows 模式窗长由 jsonl 决定（{sample_win}s），"
                    f"但命令行/配置指定 window_sec={cfg.window_sec}；"
                    f"方案 A 下不允许覆盖窗长。请去掉 --window，"
                    f"或改用 manifest 模式自行滑窗。"
                )
    else:
        samples = load_all_samples(
            fake_manifest=cfg.manifest_fake,
            real_manifest=cfg.manifest_real,
            category=cfg.category,
            limit=cfg.limit,
            wav_dir_fake=cfg.wav_dir_fake,
            wav_dir_real=cfg.wav_dir_real,
            window_sec=cfg.window_sec,
        )
    print(f"加载样本: {len(samples)} 条 (mode={cfg.mode}, category={cfg.category}, limit={cfg.limit})")

    # ---- 3. 创建日志写入器 ----
    manifest_paths = (
        [str(cfg.windows_jsonl)] if cfg.mode == "windows"
        else [str(cfg.manifest_fake), str(cfg.manifest_real)]
    )
    # windows 模式窗长由样本派生（cfg.window_sec 可能为 None）
    log_window = samples[0].window_len if (cfg.mode == "windows" and samples) else cfg.window_sec
    log_writer = LogWriter(
        model_name=adapter.name,
        window_sec=log_window,
        model_dir=getattr(adapter, "model_dir", ""),
        device=getattr(adapter, "device", "unknown"),
        threshold=adapter.threshold,
        manifest_paths=manifest_paths,
        notes=cfg.notes,
        logs_root=cfg.logs_root,
        project_root=cfg.project_root,
    )

    # ---- 4. warmup：跑 N 条消化 GPU 首次开销，不进日志 ----
    # 用尾部样本白跑（不污染前 N 条正式数据），样本量太少时跳过
    if cfg.warmup > 0 and len(samples) > 2 * cfg.warmup:
        print(f"warmup: 白跑尾部 {cfg.warmup} 条（不进日志，消化 GPU 首次开销）...")
        for s in samples[-cfg.warmup:]:
            try:
                raw, sr, _ = load_wav_segment_raw(s.wav_path, s.start_sec, s.window_len)
                wav = preprocess(raw, sr)
                predict(wav, adapter)
            except Exception as e:
                print(f"  warmup 跳过 {s.file_name}: {e}")
        print(f"warmup 完成，正式跑全部 {len(samples)} 条")
    elif cfg.warmup > 0:
        print(f"[warn] 样本太少（{len(samples)} 条），跳过 warmup 以避免与正式样本重叠")

    # ---- 5. 正式计时跑 ----
    run_start = time.perf_counter()  # 全局计时起点
    logged_samples = []
    errors = 0

    for idx, s in enumerate(samples):
        try:
            # 边界检查（不静默通过）
            warning = s.validate()

            # 阶段1：加载（读文件 + seek）
            t0 = time.perf_counter()
            raw, sr, actual_window_sec = load_wav_segment_raw(
                s.wav_path, s.start_sec, s.window_len)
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
                "requested_window_sec": s.window_len,
                "actual_window_sec": round(actual_window_sec, 3),
                "t_load_ms": round((t1 - t0) * 1000, 2),
                "t_preprocess_ms": round((t2 - t1) * 1000, 2),
                "t_infer_ms": round((t3 - t2) * 1000, 2),
                "t_total_ms": round((t3 - t0) * 1000, 2),
                "raw_score": result.raw_score,
                "fake_prob": result.fake_prob,
                "threshold": result.threshold,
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

        # 进度提示（用全局 elapsed）
        if (idx + 1) % 100 == 0:
            elapsed = time.perf_counter() - run_start
            print(f"  进度: {idx + 1}/{len(samples)} "
                  f"(errors={errors}, elapsed={elapsed:.1f}s)")

    # ---- 6. 收尾：写 summary ----
    fake_count = sum(1 for s in logged_samples
                     if s.get("gt_label") == "fake" and "pred_label" in s)
    real_count = sum(1 for s in logged_samples
                     if s.get("gt_label") == "real" and "pred_label" in s)
    log_writer.finalize(
        samples=logged_samples,
        num_samples=len(logged_samples),
        fake_count=fake_count,
        real_count=real_count,
    )

    return log_writer.run_dir


def main():
    parser = argparse.ArgumentParser(description="TTS fake detection benchmark")
    parser.add_argument("--config", type=str, default=None,
                        help="yaml 配置路径；默认用 configs/benchmark_config_finetuned.yaml")
    parser.add_argument("--model", choices=["wav2vec2", "ishiki"], default=None,
                        help="覆盖 yaml 里的 model")
    parser.add_argument("--model-dir", type=str, default=None,
                        help="覆盖 yaml 里的 model_dir（模型目录）")
    parser.add_argument("--window", type=float, default=None,
                        help="覆盖 yaml 里的 window_sec（秒）；manifest 模式生效，windows 模式传了会报错")
    parser.add_argument("--limit", type=int, default=None,
                        help="覆盖 yaml 里的 limit（每类别条数）")
    parser.add_argument("--category", choices=["fake", "real", "mix"], default=None,
                        help="覆盖 yaml 里的 category")
    parser.add_argument("--warmup", type=int, default=None,
                        help="覆盖 yaml 里的 warmup")
    parser.add_argument("--notes", type=str, default=None,
                        help="覆盖 yaml 里的 notes")
    parser.add_argument("--print-config", action="store_true",
                        help="只打印解析后的生效配置，不运行 benchmark")
    args = parser.parse_args()

    cli_overrides = {
        "model": args.model,
        "model_dir": args.model_dir,
        "window_sec": args.window,
        "limit": args.limit,
        "category": args.category,
        "warmup": args.warmup,
        "notes": args.notes,
    }

    cfg = load_config(config_path=args.config, cli_overrides=cli_overrides)

    if args.print_config:
        import json
        print("=== 生效配置 ===")
        print(json.dumps({
            "model": cfg.model,
            "model_dir": cfg.model_dir,
            "mode": cfg.mode,
            "window_sec": cfg.window_sec,
            "limit": cfg.limit,
            "category": cfg.category,
            "warmup": cfg.warmup,
            "notes": cfg.notes,
            "manifest_fake": str(cfg.manifest_fake),
            "manifest_real": str(cfg.manifest_real),
            "wav_dir_fake": str(cfg.wav_dir_fake),
            "wav_dir_real": str(cfg.wav_dir_real),
            "windows_jsonl": str(cfg.windows_jsonl),
            "data_root": str(cfg.data_root),
            "logs_root": str(cfg.logs_root),
            "project_root": str(cfg.project_root),
        }, ensure_ascii=False, indent=2))
        return

    run_benchmark(cfg)


if __name__ == "__main__":
    main()
