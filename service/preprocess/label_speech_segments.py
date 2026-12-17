"""为 data_left_no_ring 数据集打"有效语音段"标签。

背景:
    dataset/data_left_no_ring/{fake,real}/*.wav  （8kHz/单声道/16bit，已去响铃尾部）
    需要为每条 wav 标出真实有效的人声段 (start_sec, end_sec)，供后人训练/清洗使用。

用法:
    cd /home/zimeng/work/projects/TTS/service

    # 全量打标签（默认 webrtcvad，输出分 category 两个 jsonl）
    conda run -n tts-env python preprocess/label_speech_segments.py

    # 只跑对比模式：10 条样本（5 fake + 5 real），A(webrtcvad) vs C(silero)
    conda run -n tts-env python preprocess/label_speech_segments.py --compare --compare-n 5

    # 指定方法 / 输出
    conda run -n tts-env python preprocess/label_speech_segments.py \
        --method webrtcvad --out-dir /home/zimeng/work/projects/TTS/dataset/data_left_no_ring

输出:
    {out_dir}/manifest_fake.jsonl
    {out_dir}/manifest_real.jsonl
    每行一个 JSON 对象，字段见下方 RECORD 示例。

RECORD 示例:
    {
      "file_name": "ygxt_20261205153504_2253_15755059652.wav",
      "category": "fake",
      "sample_rate": 8000,
      "channels": 1,
      "duration_sec": 23.25,
      "num_segments": 1,
      "segments": [{"start_sec": 0.42, "end_sec": 21.87}],
      "speech_ratio": 0.92,
      "head_silence_sec": 0.42,
      "tail_silence_sec": 1.38,
      "vad": {"method": "webrtcvad", "aggressiveness": 2, ...},
      "warnings": []
    }

设计约定（沿用项目习惯）:
    - 数据条件不匹配（格式不符、无语音、seg 异常）时不静默通过，写进 warnings 并在汇总里打印
    - 零裸异常吞掉；单文件失败默认报错中止（--continue-on-error 可放宽但会记 warning）

只读保护（重要）:
    - 输入 wav 一律 wave.open(path, 'rb') 只读打开，绝不写入/覆盖/删除原 wav
    - 所有输出只写 JSONL 到 out_dir，与 wav 目录分离；out_dir 默认是 data_root，
      但产出的文件名是 manifest_*.jsonl / compare_*.jsonl，与 *.wav 不冲突
"""
import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

# ---------------- 默认路径（项目约定） ----------------
DEFAULT_DATA_ROOT = Path("/home/zimeng/work/projects/TTS/dataset/data_left_no_ring")
CATEGORIES = ("fake", "real")

# 平滑参数（两种 VAD 共用，保证可对比）
FRAME_MS = 30                 # VAD 帧长（webrtcvad 仅支持 10/20/30ms）
MIN_SEG_MS = 200              # 短于该值的语音段丢弃（呼吸/毛刺）
MIN_SILENCE_MERGE_MS = 300    # 两段之间静音短于该值则合并
PAD_MS = 40                   # 语音段前后各延伸的保护边

EXPECT_SR = 8000
EXPECT_CH = 1


# ---------------- wav 读取 ----------------
def read_wav_pcm(path: Path):
    """读 16bit PCM wav，返回 (sr, nch, samples_float64[-1,1])。"""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        nframes = w.getnframes()
        raw = w.readframes(nframes)
    if sw != 2:
        raise ValueError(f"{path.name}: 非 16bit PCM (sampwidth={sw})，不支持")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if nch == 2:
        pcm = pcm.reshape(-1, 2).mean(axis=1)
    return sr, nch, pcm


# ---------------- VAD 后端 ----------------
def vad_webrtcvad(pcm: np.ndarray, sr: int, aggressiveness: int = 2):
    """返回每帧布尔数组：True=有人声。帧长 FRAME_MS。"""
    import webrtcvad
    vad = webrtcvad.Vad(aggressiveness)
    frame_len = int(sr * FRAME_MS / 1000)
    n_frames = len(pcm) // frame_len
    flags = np.zeros(n_frames, dtype=bool)
    pcm_int16 = (pcm[: n_frames * frame_len] * 32768.0).astype(np.int16)
    for i in range(n_frames):
        seg = pcm_int16[i * frame_len : (i + 1) * frame_len]
        flags[i] = vad.is_speech(seg.tobytes(), sr)
    return flags


def vad_silero(pcm: np.ndarray, sr: int, threshold: float = 0.5):
    """返回每帧布尔数组：True=有人声。依赖 torch + silero-vad。"""
    import torch  # noqa
    model, _ = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        trust_repo=True,
        verbose=False,
    )
    tensor = torch.from_numpy(pcm).float()
    frame_len = 512  # silero 8k 模型固定 512 点/帧 = 64ms
    n_frames = len(pcm) // frame_len
    flags = np.zeros(n_frames, dtype=bool)
    for i in range(n_frames):
        chunk = tensor[i * frame_len : (i + 1) * frame_len]
        if len(chunk) < frame_len:
            break
        prob = model(chunk, sr).item()
        flags[i] = prob >= threshold
    return flags, frame_len / sr  # 注意：silero 帧长与 webrtcvad 不同


# ---------------- 帧布尔数组 -> 段 ----------------
def frames_to_segments(flags: np.ndarray, frame_sec: float, total_sec: float):
    """把逐帧人声布尔数组转成 [start_sec, end_sec] 列表，含平滑合并。"""
    segments = []
    n = len(flags)
    i = 0
    while i < n:
        if flags[i]:
            j = i
            while j < n and flags[j]:
                j += 1
            start = i * frame_sec
            end = min(j * frame_sec, total_sec)
            segments.append([start, end])
            i = j
        else:
            i += 1

    # 前后保护边
    pad = PAD_MS / 1000.0
    segments = [[max(0.0, s - pad), min(total_sec, e + pad)] for s, e in segments]

    # 合并间隔 < MIN_SILENCE_MERGE_MS 的段
    merged = []
    gap_tol = MIN_SILENCE_MERGE_MS / 1000.0
    for seg in segments:
        if merged and seg[0] - merged[-1][1] <= gap_tol:
            merged[-1][1] = seg[1]
        else:
            merged.append(seg)

    # 丢弃短于 MIN_SEG_MS 的段
    min_seg = MIN_SEG_MS / 1000.0
    merged = [[s, e] for s, e in merged if (e - s) >= min_seg]
    return merged


# ---------------- 单文件打标签 ----------------
def label_one(path: Path, method: str, vad_params: dict) -> dict:
    sr, nch, pcm = read_wav_pcm(path)
    total_sec = len(pcm) / sr

    warnings = []
    if sr != EXPECT_SR:
        warnings.append(f"unexpected_sample_rate:{sr}")
    if nch != EXPECT_CH:
        warnings.append(f"unexpected_channels:{nch}")

    if method == "webrtcvad":
        frame_sec = FRAME_MS / 1000.0
        flags = vad_webrtcvad(pcm, sr, aggressiveness=vad_params.get("aggressiveness", 2))
    elif method == "silero":
        flags, frame_sec = vad_silero(pcm, sr, threshold=vad_params.get("threshold", 0.5))
    else:
        raise ValueError(f"未知 VAD 方法: {method}")

    segments = frames_to_segments(flags, frame_sec, total_sec)

    if not segments:
        warnings.append("no_speech_detected")
        speech_sec = 0.0
        head_sil = total_sec
        tail_sil = 0.0
    else:
        speech_sec = sum(e - s for s, e in segments)
        head_sil = segments[0][0]
        tail_sil = total_sec - segments[-1][1]

    record = {
        "file_name": path.name,
        "category": path.parent.name,
        "sample_rate": sr,
        "channels": nch,
        "duration_sec": round(total_sec, 3),
        "num_segments": len(segments),
        "segments": [
            {"start_sec": round(s, 3), "end_sec": round(e, 3)} for s, e in segments
        ],
        "speech_ratio": round(speech_sec / total_sec, 3) if total_sec > 0 else 0.0,
        "head_silence_sec": round(head_sil, 3),
        "tail_silence_sec": round(tail_sil, 3),
        "vad": {
            "method": method,
            "frame_ms": FRAME_MS if method == "webrtcvad" else 64,
            "min_seg_ms": MIN_SEG_MS,
            "min_silence_merge_ms": MIN_SILENCE_MERGE_MS,
            "pad_ms": PAD_MS,
            **vad_params,
        },
        "warnings": warnings,
    }
    return record


# ---------------- 批量跑 ----------------
def iter_wavs(data_root: Path, compare: bool, compare_n: int):
    """产出 (category, path) 列表。compare 模式每类取 compare_n 条。"""
    picked = []
    for cat in CATEGORIES:
        d = data_root / cat
        wavs = sorted(d.glob("*.wav"))
        if compare:
            # 均匀抽样，覆盖不同时长
            idx = np.linspace(0, len(wavs) - 1, compare_n).astype(int)
            wavs = [wavs[i] for i in idx]
        picked.extend((cat, p) for p in wavs)
    return picked


def run_batch(args):
    files = iter_wavs(args.data_root, args.compare, args.compare_n)
    print(f"待处理 {len(files)} 条（compare={args.compare}）")

    out_dir = args.out_dir or args.data_root
    out_dir.mkdir(parents=True, exist_ok=True)

    methods = [args.method]
    if args.compare:
        methods = ["webrtcvad", "silero"]

    writers = {}
    for m in methods:
        for cat in CATEGORIES:
            fp = out_dir / f"manifest_{cat}.jsonl" if not args.compare else out_dir / f"compare_{m}_{cat}.jsonl"
            writers[(m, cat)] = fp.open("w", encoding="utf-8")

    summary = {m: {"ok": 0, "warn": 0, "seg_hist": {}} for m in methods}

    for cat, path in files:
        for m in methods:
            vad_params = {"aggressiveness": 2} if m == "webrtcvad" else {"threshold": 0.5}
            rec = label_one(path, m, vad_params)
            writers[(m, cat)].write(json.dumps(rec, ensure_ascii=False) + "\n")
            summary[m]["ok"] += 1
            if rec["warnings"]:
                summary[m]["warn"] += 1
            summary[m]["seg_hist"][rec["num_segments"]] = summary[m]["seg_hist"].get(rec["num_segments"], 0) + 1

    for w in writers.values():
        w.close()

    print("\n=== 汇总 ===")
    for m, s in summary.items():
        print(f"[{m}] ok={s['ok']} warn={s['warn']} seg分布={s['seg_hist']}")
    print(f"\n输出目录: {out_dir}")


def main():
    ap = argparse.ArgumentParser(description="为 data_left_no_ring 打有效语音段标签")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--out-dir", type=Path, default=None, help="默认写到 data-root 下")
    ap.add_argument("--method", choices=["webrtcvad", "silero"], default="webrtcvad")
    ap.add_argument("--compare", action="store_true", help="对比模式：同时跑两种方法，每类抽 compare_n 条")
    ap.add_argument("--compare-n", type=int, default=5, help="对比模式每类抽样条数（默认 5，共 10 条）")
    args = ap.parse_args()
    run_batch(args)


if __name__ == "__main__":
    main()
