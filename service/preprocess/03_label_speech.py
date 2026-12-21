"""03_label：为 data_left_no_ring 数据集打"有效语音段"标签。

用法（先 conda activate tts-env，再直接 python）:
    cd /home/zimeng/work/projects/TTS/service/preprocess
    python 03_label_speech.py                # 按 pipeline_config.json 跑（方法/开关都在配置里）
    python 03_label_speech.py --run           # 强制跑（无视 enabled）
    python 03_label_speech.py --print-config # 只打印配置不跑
    python 03_label_speech.py --compare       # 覆盖配置，跑 A(webrtcvad) vs C(silero) 对比

输出命名（cat + method 自动区分，不互相覆盖）:
    {out_dir}/manifest_{cat}_{method}.jsonl       # 例如 manifest_fake_webrtcvad.jsonl
    {out_dir}/compare_{method}_{cat}.jsonl          # --compare 模式额外产出

只读保护:
    - 输入 wav 一律 wave.open(path, 'rb') 只读，绝不修改/覆盖/删除原 wav
    - 输出只写 JSONL，文件名与 *.wav 不冲突
"""
import argparse
import json
import wave
from pathlib import Path

import numpy as np

DEFAULT_CONFIG_PATH = Path(__file__).parent / "pipeline_config.yaml"

EXPECT_SR = 8000
EXPECT_CH = 1


def load_cfg(step: str, config_path: Path | None = None) -> dict:
    import yaml
    path = config_path or DEFAULT_CONFIG_PATH
    return yaml.safe_load(path.read_text(encoding="utf-8"))[step]


# ---------------- wav 读取 ----------------
# webrtcvad 支持的采样率（8k/16k/32k/48k），其它采样率先重采样到 16k
WEBRTCVAD_SUPPORTED_SR = (8000, 16000, 32000, 48000)
VAD_TARGET_SR = 16000


def read_wav_pcm(path: Path):
    """读 16bit PCM wav，返回 (sr, nch, samples_float64[-1,1])。只读。

    如果采样率不在 webrtcvad 支持列表（8k/16k/32k/48k），自动重采样到 16k。
    """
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

    # 采样率不在 webrtcvad 支持列表 -> 重采样到 16k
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
        flags[i] = vad.is_speech(pcm16[i * frame_len : (i + 1) * frame_len].tobytes(), sr)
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
        chunk = tensor[i * frame_len : (i + 1) * frame_len]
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
def label_one(path, method, vad_cfg, category):
    """打单文件标签。

    Args:
        path: wav 文件路径
        method: VAD 方法
        vad_cfg: VAD 参数
        category: 从 yaml 配置传入的类别标签（不再从目录名推导）
    """
    sr, nch, pcm = read_wav_pcm(path)
    total_sec = len(pcm) / sr
    warnings = []
    if sr != EXPECT_SR:
        warnings.append(f"unexpected_sample_rate:{sr}")
    if nch != EXPECT_CH:
        warnings.append(f"unexpected_channels:{nch}")

    common = {
        "min_seg_ms": vad_cfg["min_seg_ms"],
        "min_merge_ms": vad_cfg["min_silence_merge_ms"],
        "pad_ms": vad_cfg["pad_ms"],
    }
    if method == "webrtcvad":
        flags, frame_sec = vad_webrtcvad(pcm, sr, vad_cfg["webrtcvad"]["aggressiveness"],
                                        vad_cfg["webrtcvad"]["frame_ms"])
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
        "file_name": path.name,
        "category": category,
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


def iter_wavs(data_root, cats, compare, compare_n):
    """遍历 data_root 下的 wav 文件。

    取数规则：扫描 data_root/<cat>/*.wav，category 从子目录名推导。
    若 data_root 下直接平铺 *.wav（无子目录），则退化为平铺模式，
    category 用 yaml 里配置的第一个。
    """
    # 优先：<data_root>/<cat>/*.wav 结构
    cat_map = {}
    for cat_dir in sorted(Path(data_root).iterdir()):
        if cat_dir.is_dir() and cat_dir.name in cats:
            ws = sorted(cat_dir.glob("*.wav"))
            if ws:
                cat_map[cat_dir.name] = ws

    if cat_map:
        # 校验 yaml 配置里的 cat 都有数据
        missing = [c for c in cats if c not in cat_map]
        if missing:
            print(f"[warn] 配置中的 category 在 {data_root} 下没找到 wav: {missing}")
        files = []
        for cat, ws in cat_map.items():
            if compare:
                idx = np.linspace(0, len(ws) - 1, compare_n).astype(int)
                ws = [ws[i] for i in idx]
            files.extend([(cat, p) for p in ws])
        if not files:
            raise FileNotFoundError(f"{data_root}/<cat>/*.wav 下没找到任何 wav 文件")
        return files

    # 退化：平铺 data_root/*.wav
    wavs = sorted(Path(data_root).glob("*.wav"))
    if not wavs:
        raise FileNotFoundError(f"{data_root} 下没找到任何 wav 文件（平铺或 <cat>/ 子目录均无）")
    if compare:
        idx = np.linspace(0, len(wavs) - 1, compare_n).astype(int)
        wavs = [wavs[i] for i in idx]
    cat = cats[0] if cats else "unknown"
    return [(cat, p) for p in wavs]


def run(cfg, force_compare=False):
    data_root = Path(cfg["data_root"])
    out_dir = Path(cfg.get("out_dir") or cfg["data_root"])
    out_dir.mkdir(parents=True, exist_ok=True)
    compare = force_compare or cfg.get("compare", False)
    compare_n = cfg.get("compare_n", 5)
    cats = cfg.get("categories", ["fake", "real"])
    methods = ["webrtcvad", "silero"] if compare else cfg["methods"]
    vad_cfg = cfg["vad"]

    files = iter_wavs(data_root, cats, compare, compare_n)
    print(f"待处理 {len(files)} 条，方法={methods}，compare={compare}")

    writers = {}
    for m in methods:
        for cat in cats:
            name = f"compare_{m}_{cat}.jsonl" if compare else f"manifest_{cat}_{m}.jsonl"
            writers[(m, cat)] = (out_dir / name).open("w", encoding="utf-8")

    summary = {m: {"ok": 0, "warn": 0, "seg_hist": {}} for m in methods}
    for cat, path in files:
        for m in methods:
            rec = label_one(path, m, vad_cfg, category=cat)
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
    ap = argparse.ArgumentParser(description="03_label：打有效语音段标签")
    ap.add_argument("--config", type=str, default=None,
                    help="指定 yaml 配置路径；默认 pipeline_config.yaml")
    ap.add_argument("--run", action="store_true", help="无视 enabled 开关强制跑")
    ap.add_argument("--print-config", action="store_true", help="只打印配置不跑")
    ap.add_argument("--compare", action="store_true", help="覆盖配置，跑 A/C 对比")
    args = ap.parse_args()

    config_path = Path(args.config) if args.config else None
    cfg = load_cfg("step_03_label", config_path=config_path)
    print(f"配置文件: {config_path or DEFAULT_CONFIG_PATH}")
    print("配置:", json.dumps(cfg, ensure_ascii=False, indent=2))
    if args.print_config:
        return
    if not cfg.get("enabled") and not args.run and not args.compare:
        print("enabled=false，跳过。加 --run 或 --compare 跑。")
        return
    run(cfg, force_compare=args.compare)


if __name__ == "__main__":
    main()
