"""06_sliding_window：在统一清单上生成 1s 候选窗（只记时间，不物理切）。

输入：<out>/manifests/05_all.jsonl
输出：<out>/manifests/06_windows.jsonl

设计：
  - 用最细 hop（YAML hop_sec）生成候选窗，val/test 的重叠在 07 里按 eval_hop 抽稀
  - 窗内有效语音占比低于 min_speech_ratio 的窗丢弃
  - 每条 wav 最多保留 max_windows_per_wav 个候选窗，超出随机抽
  - 每条 wav 的时长和 VAD 段直接来自 05 清单，不再二次查表

用法（在 service/preprocess 下）：
    python 06_sliding_window.py --output /data/ds_v1
    python 06_sliding_window.py --output /data/ds_v1 --run
"""
import numpy as np

from common import (
    Context,
    context_from_args,
    load_config,
    print_step_config,
    read_jsonl,
    step_parser,
    write_jsonl,
)

STEP_KEY = "step_06_window"


def speech_in_window(win_start: float, win_end: float, segments: list[dict]) -> float:
    """计算 [win_start, win_end] 与所有 VAD 段的交集总时长。"""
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
) -> list[dict]:
    """对单条 wav 生成候选窗。

    - duration <= window_sec：整条作为 1 窗（pad 由训练侧负责）
    - 其余：从 0 开始按 hop 滑动，窗内语音占比达标才保留
    - 尾部不足 window_sec 时从末尾补一窗，避免丢尾
    - 全部被过滤掉时保留 1 窗兜底（speech_ratio=0），由 07 决定是否使用
    """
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
        ratio = speech_in_window(start, end, segments) / window_sec
        if ratio >= min_speech_ratio:
            windows.append({
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "speech_ratio": round(ratio, 3),
            })
        start += hop_sec

    last_start = duration - window_sec
    last_attempt = start - hop_sec
    if last_start > 0 and last_start > last_attempt + 1e-6:
        ratio = speech_in_window(last_start, duration, segments) / window_sec
        if ratio >= min_speech_ratio:
            windows.append({
                "start_sec": round(last_start, 3),
                "end_sec": round(duration, 3),
                "speech_ratio": round(ratio, 3),
            })

    if not windows:
        windows.append({
            "start_sec": 0.0,
            "end_sec": round(min(duration, window_sec), 3),
            "speech_ratio": 0.0,
        })

    if len(windows) > max_per_wav:
        idx = rng.choice(len(windows), size=max_per_wav, replace=False)
        windows = [windows[i] for i in sorted(idx)]

    return windows


def run(ctx: Context) -> None:
    cfg = ctx.cfg[STEP_KEY]
    window_sec = float(cfg.get("window_sec", 1.0))
    hop_sec = float(cfg.get("hop_sec", 0.5))
    min_speech_ratio = float(cfg.get("min_speech_ratio", 0.5))
    max_per_wav = int(cfg.get("max_windows_per_wav", 10))
    seed = int(cfg.get("seed", 42))

    if window_sec <= 0 or hop_sec <= 0:
        raise ValueError("window_sec / hop_sec 必须大于 0")

    records = read_jsonl(ctx.all_manifest)
    if not records:
        raise ValueError(f"{ctx.all_manifest} 为空")

    rng = np.random.default_rng(seed)
    out: list[dict] = []

    for rec in records:
        wins = cut_windows(
            duration=float(rec["duration_sec"]),
            segments=rec["segments"],
            window_sec=window_sec,
            hop_sec=hop_sec,
            min_speech_ratio=min_speech_ratio,
            max_per_wav=max_per_wav,
            rng=rng,
        )
        for i, w in enumerate(wins):
            out.append({
                "category": rec["category"],
                "label": rec["label"],
                "file_name": rec["file_name"],
                "src_rel_path": rec["src_rel_path"],
                "cluster_tag": rec["cluster_tag"],
                "duration_sec": rec["duration_sec"],
                "window_idx": i,
                "start_sec": w["start_sec"],
                "end_sec": w["end_sec"],
                "speech_ratio": w["speech_ratio"],
            })

    write_jsonl(out, ctx.windows_manifest)

    print("=== 汇总 ===")
    for cat in ctx.categories.values():
        cat_wins = [w for w in out if w["category"] == cat.name]
        n_wavs = len({w["src_rel_path"] for w in cat_wins})
        avg = len(cat_wins) / max(n_wavs, 1)
        print(f"[{cat.name}] wav={n_wavs}, 候选窗={len(cat_wins)}, 平均 {avg:.2f}/wav")
    print(f"总计 {len(out)} 个候选窗 -> {ctx.windows_manifest}")


def main():
    ap = step_parser("06_sliding_window：生成候选窗")
    args = ap.parse_args()

    cfg = load_config(args.config)
    print_step_config(cfg, STEP_KEY, args.config)
    if args.print_config:
        return
    if not cfg[STEP_KEY].get("enabled") and not args.run:
        print(f"{STEP_KEY}.enabled=false，跳过。加 --run 强制执行。")
        return

    ctx = context_from_args(args)
    run(ctx)


if __name__ == "__main__":
    main()
