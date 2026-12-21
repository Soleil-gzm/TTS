"""06_sliding_window：在 05 拆分后的 manifest 上切 1s 固定窗，记录 start/end。

用法（先 conda activate tts-env）:
    cd /home/zimeng/work/projects/TTS/service/preprocess
    python 06_sliding_window.py                # 按 pipeline_config.yaml 跑
    python 06_sliding_window.py --run           # 无视 enabled 强制跑
    python 06_sliding_window.py --print-config # 只打印配置不跑

设计:
    - 不物理切 wav，只在 jsonl 里记录 (file_name, start_sec, end_sec)
    - 训练时由 Dataset 按 start/end 读 wav 对应区间
    - train: window=1s, hop=0.5s (50% overlap)
    - val/test: window=1s, hop=1.0s (无 overlap)
    - 用 03 的 VAD segments 过滤"窗内有效语音占比 < min_speech_ratio"的窗
    - 每条 wav 最多 max_windows_per_wav 个窗，超出随机抽

输出:
    out_dir/
      train_windows.jsonl
      val_windows.jsonl
      test_windows.jsonl
      window_summary.json

每行一条窗:
    {
      "category": "fake",
      "file_name": "xxx.wav",
      "src_rel_path": "train/fake/xxx.wav",
      "cluster_tag": "fake_c0",
      "split": "train",
      "window_idx": 2,
      "start_sec": 1.0,
      "end_sec": 2.0,
      "speech_ratio": 0.85
    }
"""
import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_CONFIG_PATH = Path(__file__).parent / "pipeline_config.yaml"


def load_cfg(step: str, config_path: Path | None = None) -> dict:
    import yaml
    path = config_path or DEFAULT_CONFIG_PATH
    return yaml.safe_load(path.read_text(encoding="utf-8"))[step]


def load_manifest(p: Path) -> list[dict]:
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_vad_index(vad_manifest_dir: Path, cats: list[str], method: str = "webrtcvad") -> dict:
    """读 03 的 VAD manifest，返回 {file_name: segments} 索引。"""
    idx = {}
    for cat in cats:
        p = vad_manifest_dir / f"manifest_{cat}_{method}.jsonl"
        if not p.exists():
            print(f"[warn] VAD manifest 不存在: {p}")
            continue
        for rec in load_manifest(p):
            idx[rec["file_name"]] = rec.get("segments", [])
    return idx


def speech_in_window(win_start: float, win_end: float, segments: list[dict]) -> float:
    """计算 [win_start, win_end] 和所有 VAD segments 的交集总时长。"""
    total = 0.0
    for seg in segments:
        s = max(win_start, seg["start_sec"])
        e = min(win_end, seg["end_sec"])
        if e > s:
            total += e - s
    return total


def cut_windows(
    duration: float,
    segments: list[dict],
    window_sec: float,
    hop_sec: float,
    min_speech_ratio: float,
    max_per_wav: int,
    rng: np.random.Generator,
):
    """对单条 wav 切窗，返回 [{start_sec, end_sec, speech_ratio}, ...]。

    规则:
      - duration < window_sec: 整条作为 1 窗（pad 由 Dataset 负责）
      - 否则从 0 开始滑动，每窗与 segments 交集 / window_sec >= min_speech_ratio 才保留
      - 尾部不足 window_sec 的窗: eval 丢弃（避免和前一窗重叠）；train 保留最后一窗
    """
    # 短录音兜底
    if duration <= window_sec:
        sp = speech_in_window(0.0, duration, segments)
        return [{
            "start_sec": 0.0,
            "end_sec": round(duration, 3),
            "speech_ratio": round(sp / window_sec, 3),
        }]

    windows = []
    start = 0.0
    while start + window_sec <= duration:
        end = start + window_sec
        sp = speech_in_window(start, end, segments)
        ratio = sp / window_sec
        if ratio >= min_speech_ratio:
            windows.append({
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "speech_ratio": round(ratio, 3),
            })
        start += hop_sec

    # 尾部不足 window_sec 的处理: train 用最后一窗（从末尾往前 window_sec）
    last_start = duration - window_sec
    if last_start > 0 and start - hop_sec < last_start + 1e-6:
        sp = speech_in_window(last_start, duration, segments)
        ratio = sp / window_sec
        if ratio >= min_speech_ratio:
            windows.append({
                "start_sec": round(last_start, 3),
                "end_sec": round(duration, 3),
                "speech_ratio": round(ratio, 3),
            })

    # 兜底: 如果全部被 VAD 过滤掉，整条 pad 为 1 窗
    if not windows:
        windows.append({
            "start_sec": 0.0,
            "end_sec": round(min(duration, window_sec), 3),
            "speech_ratio": 0.0,
        })

    # 上限: 随机抽 max_per_wav
    if len(windows) > max_per_wav:
        idx = rng.choice(len(windows), size=max_per_wav, replace=False)
        windows = [windows[i] for i in sorted(idx)]

    return windows


def run(cfg):
    manifests_dir = Path(cfg["manifests_dir"])
    vad_manifest_dir = Path(cfg["vad_manifest_dir"])
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cats = cfg.get("categories", ["fake", "real"])
    window_sec = float(cfg.get("window_sec", 1.0))
    min_speech_ratio = float(cfg.get("min_speech_ratio", 0.5))
    max_per_wav = int(cfg.get("max_windows_per_wav", 10))
    vad_method = cfg.get("vad_method", "webrtcvad")
    train_hop = float(cfg["train_hop_sec"])
    eval_hop = float(cfg["eval_hop_sec"])
    seed = int(cfg.get("seed", 42))

    rng = np.random.default_rng(seed)

    # 构建 VAD 索引
    vad_idx = build_vad_index(vad_manifest_dir, cats, vad_method)
    print(f"VAD 索引: {len(vad_idx)} 条")

    summary = {}

    for split in ("train", "val", "test"):
        manifest_p = manifests_dir / f"{split}.jsonl"
        if not manifest_p.exists():
            print(f"[skip] {manifest_p} 不存在")
            continue
        records = load_manifest(manifest_p)
        hop = train_hop if split == "train" else eval_hop

        out_p = out_dir / f"{split}_windows.jsonl"
        n_windows_total = 0
        n_wavs_used = 0
        with out_p.open("w", encoding="utf-8") as f:
            for rec in records:
                fn = rec["file_name"]
                segments = vad_idx.get(fn, [])
                # 从 03 manifest 里拿时长；若没有则扫 wav 文件
                duration = None
                for seg in segments:
                    pass  # segments 不含 duration，需要从别处拿
                # 直接从 vad manifest 取 duration（如果能找到原记录）
                # 简化: 通过文件名匹配 03 manifest
                duration = lookup_duration(vad_manifest_dir, cats, vad_method, fn)
                if duration is None:
                    print(f"[warn] 找不到 {fn} 的时长，跳过")
                    continue

                wins = cut_windows(
                    duration=duration,
                    segments=segments,
                    window_sec=window_sec,
                    hop_sec=hop,
                    min_speech_ratio=min_speech_ratio,
                    max_per_wav=max_per_wav,
                    rng=rng,
                )
                for i, w in enumerate(wins):
                    f.write(json.dumps({
                        "category": rec["category"],
                        "file_name": fn,
                        "src_rel_path": rec["rel_path"],
                        "cluster_tag": rec["cluster_tag"],
                        "split": split,
                        "window_idx": i,
                        "start_sec": w["start_sec"],
                        "end_sec": w["end_sec"],
                        "speech_ratio": w["speech_ratio"],
                    }, ensure_ascii=False) + "\n")
                n_windows_total += len(wins)
                n_wavs_used += 1

        summary[split] = {
            "wavs": n_wavs_used,
            "windows": n_windows_total,
            "avg_windows_per_wav": round(n_windows_total / max(n_wavs_used, 1), 2),
        }
        print(f"[{split}] wav={n_wavs_used}, 窗={n_windows_total}, 平均 {summary[split]['avg_windows_per_wav']}/wav")

    summary["config"] = {
        "window_sec": window_sec,
        "train_hop_sec": train_hop,
        "eval_hop_sec": eval_hop,
        "min_speech_ratio": min_speech_ratio,
        "max_windows_per_wav": max_per_wav,
    }
    summary_p = out_dir / "window_summary.json"
    summary_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n汇总: {summary_p}")


# 缓存 duration 查询（避免重复读 manifest）
_duration_cache = {}


def lookup_duration(vad_manifest_dir: Path, cats: list[str], method: str, file_name: str):
    """从 03 manifest 里查 file_name 的 duration_sec。"""
    if not _duration_cache:
        for cat in cats:
            p = vad_manifest_dir / f"manifest_{cat}_{method}.jsonl"
            if not p.exists():
                continue
            for rec in load_manifest(p):
                _duration_cache[rec["file_name"]] = rec.get("duration_sec")
    return _duration_cache.get(file_name)


def main():
    ap = argparse.ArgumentParser(description="06_sliding_window：1s 固定窗切分")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--run", action="store_true", help="无视 enabled 强制跑")
    ap.add_argument("--print-config", action="store_true")
    args = ap.parse_args()

    config_path = Path(args.config) if args.config else None
    cfg = load_cfg("step_06_sliding_window", config_path=config_path)
    print(f"配置文件: {config_path or DEFAULT_CONFIG_PATH}")
    print("配置:", json.dumps(cfg, ensure_ascii=False, indent=2))
    if args.print_config:
        return
    if not cfg.get("enabled") and not args.run:
        print("enabled=false，跳过。加 --run 跑。")
        return
    run(cfg)


if __name__ == "__main__":
    main()
