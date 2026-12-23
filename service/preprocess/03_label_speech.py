"""03_label_speech：为每条 wav 标注有效语音段（VAD）。

输入：<out>/wav/<category>/**/*.wav
输出：<out>/manifests/03_vad/manifest_<category>_<method>.jsonl
      对比模式额外产出 compare_<method>_<category>.jsonl

用法（在 service/preprocess 下）：
    python 03_label_speech.py --output /data/ds_v1
    python 03_label_speech.py --output /data/ds_v1 --run
    python 03_label_speech.py --output /data/ds_v1 --compare
"""
import wave
from pathlib import Path

import numpy as np

from common import (
    Context,
    Category,
    context_from_args,
    list_wavs,
    load_config,
    print_step_config,
    step_parser,
    write_jsonl,
)

STEP_KEY = "step_03_vad"

EXPECT_CH = 1

# webrtcvad 支持的采样率（8k/16k/32k/48k），其它采样率先重采样到 16k
WEBRTCVAD_SUPPORTED_SR = (8000, 16000, 32000, 48000)
VAD_TARGET_SR = 16000


# ---------------- wav 读取 ----------------
def read_wav_pcm(path: Path):
    """读 16bit PCM wav，返回 (sr, nch, samples_float64[-1,1])。只读。"""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"{path.name}: 非 16bit PCM (sampwidth={sw})，不支持")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if nch == 2:
        pcm = pcm.reshape(-1, 2).mean(axis=1)

    if sr not in WEBRTCVAD_SUPPORTED_SR:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, VAD_TARGET_SR)
        pcm = resample_poly(pcm, VAD_TARGET_SR // g, sr // g)
        sr = VAD_TARGET_SR

    return sr, nch, pcm


# ---------------- VAD 后端 ----------------
def vad_webrtcvad(pcm, sr, agg, frame_ms):
    import webrtcvad

    vad = webrtcvad.Vad(agg)
    frame_len = int(sr * frame_ms / 1000)
    n_frames = len(pcm) // frame_len
    flags = np.zeros(n_frames, dtype=bool)
    pcm16 = (pcm[: n_frames * frame_len] * 32768.0).astype(np.int16)
    for i in range(n_frames):
        flags[i] = vad.is_speech(pcm16[i * frame_len:(i + 1) * frame_len].tobytes(), sr)
    return flags, frame_ms / 1000.0


def vad_silero(pcm, sr, threshold):
    import torch

    model, _ = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad", trust_repo=True, verbose=False,
    )
    tensor = torch.from_numpy(pcm).float()
    frame_len = 512  # silero 8k 固定 512 点/帧 = 64ms
    n_frames = len(pcm) // frame_len
    flags = np.zeros(n_frames, dtype=bool)
    for i in range(n_frames):
        chunk = tensor[i * frame_len:(i + 1) * frame_len]
        if len(chunk) < frame_len:
            break
        flags[i] = model(chunk, sr).item() >= threshold
    return flags, frame_len / sr


# ---------------- 帧布尔数组 -> 段 ----------------
def frames_to_segments(flags, frame_sec, total_sec, min_seg_ms, min_merge_ms, pad_ms):
    segments = []
    i, n = 0, len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j < n and flags[j]:
                j += 1
            segments.append([i * frame_sec, min(j * frame_sec, total_sec)])
            i = j
        else:
            i += 1
    pad = pad_ms / 1000.0
    segments = [[max(0.0, s - pad), min(total_sec, e + pad)] for s, e in segments]
    merged, gap_tol = [], min_merge_ms / 1000.0
    for seg in segments:
        if merged and seg[0] - merged[-1][1] <= gap_tol:
            merged[-1][1] = seg[1]
        else:
            merged.append(seg)
    min_seg = min_seg_ms / 1000.0
    return [[s, e] for s, e in merged if (e - s) >= min_seg]


# ---------------- 单文件打标签 ----------------
def label_one(path: Path, src_rel_path: str, method: str, vad_cfg: dict,
              cat: Category, expect_sr: int) -> dict:
    sr, nch, pcm = read_wav_pcm(path)
    total_sec = len(pcm) / sr
    warnings = []
    if sr != expect_sr:
        warnings.append(f"unexpected_sample_rate:{sr}")
    if nch != EXPECT_CH:
        warnings.append(f"unexpected_channels:{nch}")

    common = {
        "min_seg_ms": vad_cfg["min_seg_ms"],
        "min_merge_ms": vad_cfg["min_silence_merge_ms"],
        "pad_ms": vad_cfg["pad_ms"],
    }
    if method == "webrtcvad":
        flags, frame_sec = vad_webrtcvad(
            pcm, sr,
            vad_cfg["webrtcvad"]["aggressiveness"],
            vad_cfg["webrtcvad"]["frame_ms"],
        )
        params = {"aggressiveness": vad_cfg["webrtcvad"]["aggressiveness"]}
    elif method == "silero":
        flags, frame_sec = vad_silero(pcm, sr, vad_cfg["silero"]["threshold"])
        params = {"threshold": vad_cfg["silero"]["threshold"]}
    else:
        raise ValueError(f"未知 VAD 方法: {method}")

    segments = frames_to_segments(flags, frame_sec, total_sec, **common)

    if not segments:
        warnings.append("no_speech_detected")
        speech_sec, head_sil, tail_sil = 0.0, total_sec, 0.0
    else:
        speech_sec = sum(e - s for s, e in segments)
        head_sil, tail_sil = segments[0][0], total_sec - segments[-1][1]

    return {
        "category": cat.name,
        "label": cat.label,
        "file_name": path.name,
        "src_rel_path": src_rel_path,
        "sample_rate": sr,
        "channels": nch,
        "duration_sec": round(total_sec, 3),
        "num_segments": len(segments),
        "segments": [{"start_sec": round(s, 3), "end_sec": round(e, 3)} for s, e in segments],
        "speech_ratio": round(speech_sec / total_sec, 3) if total_sec > 0 else 0.0,
        "head_silence_sec": round(head_sil, 3),
        "tail_silence_sec": round(tail_sil, 3),
        "vad": {
            "method": method,
            "frame_ms": round(frame_sec * 1000, 1),
            "min_seg_ms": common["min_seg_ms"],
            "min_silence_merge_ms": common["min_merge_ms"],
            "pad_ms": common["pad_ms"],
            **params,
        },
        "warnings": warnings,
    }


def collect_files(ctx: Context, compare: bool, compare_n: int) -> list[tuple[Category, Path]]:
    files: list[tuple[Category, Path]] = []
    for cat in ctx.categories.values():
        wavs = list_wavs(ctx.wav_root / cat.name, f"类别 {cat.name} 的 wav 目录")
        if compare:
            idx = np.linspace(0, len(wavs) - 1, compare_n).astype(int)
            wavs = [wavs[i] for i in idx]
        files.extend((cat, p) for p in wavs)
    return files


def run(ctx: Context) -> None:
    cfg = ctx.cfg[STEP_KEY]
    method = cfg.get("method", "webrtcvad")
    compare = bool(cfg.get("compare", False)) or ctx.force_compare
    compare_n = int(cfg.get("compare_n", 5))
    vad_cfg = cfg["vad"]
    expect_sr = int(ctx.cfg["dataset"].get("sample_rate", 8000))

    methods = ["webrtcvad", "silero"] if compare else [method]
    for m in methods:
        if m not in ("webrtcvad", "silero"):
            raise ValueError(f"未知 VAD 方法: {m}")

    files = collect_files(ctx, compare, compare_n)
    ctx.vad_dir.mkdir(parents=True, exist_ok=True)
    print(f"待处理 {len(files)} 条，方法={methods}，输出目录={ctx.vad_dir}")

    buckets: dict[tuple[str, str], list[dict]] = {
        (m, cat.name): [] for m in methods for cat in ctx.categories.values()
    }

    for cat, path in files:
        rel = str(path.relative_to(ctx.wav_root))
        for m in methods:
            rec = label_one(path, rel, m, vad_cfg, cat, expect_sr)
            buckets[(m, cat.name)].append(rec)

    print("\n=== 汇总 ===")
    for (m, cat_name), recs in buckets.items():
        if not recs:
            continue
        name = f"compare_{m}_{cat_name}.jsonl" if compare else f"manifest_{cat_name}_{m}.jsonl"
        write_jsonl(recs, ctx.vad_dir / name)
        n_warn = sum(1 for r in recs if r["warnings"])
        seg_hist: dict[int, int] = {}
        for r in recs:
            seg_hist[r["num_segments"]] = seg_hist.get(r["num_segments"], 0) + 1
        print(f"[{m}/{cat_name}] {len(recs)} 条, warn={n_warn}, seg分布={seg_hist} -> {name}")


def main():
    ap = step_parser("03_label_speech：有效语音段标注")
    ap.add_argument("--compare", action="store_true", help="强制跑 webrtcvad vs silero 对比")
    args = ap.parse_args()

    cfg = load_config(args.config)
    print_step_config(cfg, STEP_KEY, args.config)
    if args.print_config:
        return
    if not cfg[STEP_KEY].get("enabled") and not args.run and not args.compare:
        print(f"{STEP_KEY}.enabled=false，跳过。加 --run 或 --compare 强制执行。")
        return

    ctx = context_from_args(args, force_compare=args.compare)
    run(ctx)


if __name__ == "__main__":
    main()
