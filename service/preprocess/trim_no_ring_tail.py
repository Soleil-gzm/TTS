"""按 JSON 里的 duration 字段，从 wav 末尾往前切，保留最后 duration 秒。

用法:
    cd /home/zimeng/work/projects/TTS/service
    python3 preprocess/trim_no_ring_tail.py

输入:
    dataset/load_val/真人接听.json        ← real 类样本 (recording + duration)
    dataset/load_val/语音助手接听.json    ← fake 类样本
    dataset/data_left/raw/{real,fake}/*.wav   (单声道 8k 16bit)

输出:
    dataset/data_left/no_ring/{real,fake}/*.wav   ← 仅保留末尾 duration 秒

规则:
    - 以 wav 文件名为 key 查 JSON 里的 duration（秒）
    - 从最后往前保留 duration 长度，开头部分（响铃/振铃段）丢弃
    - 数据不匹配时直接报错，不静默通过
    - 零第三方依赖，仅用 stdlib wave
"""
import json
import wave
from pathlib import Path

RAW_ROOT = Path("/home/zimeng/work/projects/TTS/dataset/load_val/seed_42_zip/split")
OUT_ROOT = Path("/home/zimeng/work/projects/TTS/dataset/data_left_no_ring")

# JSON 文件 → 输出子目录类别
JSON_MAP = {
    "real": Path("/home/zimeng/work/projects/TTS/dataset/load_val/真人接听.json"),
    "fake": Path("/home/zimeng/work/projects/TTS/dataset/load_val/语音助手接听.json"),
}


def load_duration_map(json_path: Path) -> dict:
    """读 JSON，返回 {recording文件名: duration秒}。"""
    records = json.loads(json_path.read_text(encoding="utf-8"))
    mp = {}
    for r in records:
        name = r.get("recording")
        dur = r.get("duration")
        if not name or dur is None:
            raise ValueError(f"{json_path.name} 存在缺 recording/duration 的条目: {r}")
        if not isinstance(dur, (int, float)) or dur <= 0:
            raise ValueError(f"{json_path.name} duration 非法 ({dur}) for {name}")
        mp[name] = float(dur)
    return mp


def trim_one(src: Path, dst: Path, duration_sec: float) -> None:
    """读 wav，保留末尾 duration_sec 秒，写到 dst。保持原采样率/位深/声道。"""
    with wave.open(str(src), "rb") as w:
        nch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        nframes = w.getnframes()

        total_sec = nframes / sr
        if nframes == 0:
            raise RuntimeError(f"{src.name}: 空 wav")

        keep_frames = int(round(duration_sec * sr))
        if keep_frames > nframes:
            # 录音末尾截断：wav 比 JSON duration 略短是常见尾差，按实际全长输出并告警
            diff = duration_sec - total_sec
            if diff <= 1.0:
                print(f"  ⚠ {src.name}: wav {total_sec:.3f}s < JSON {duration_sec:.3f}s (差 {diff:.3f}s)，按 wav 全长保留")
                keep_frames = nframes
            else:
                raise RuntimeError(
                    f"{src.name}: wav 实际时长 {total_sec:.3f}s 远短于 JSON duration {duration_sec:.3f}s"
                    f"（差 {diff:.3f}s），拒绝静默处理"
                )

        # 跳到尾部 keep_frames
        skip = nframes - keep_frames
        w.setpos(skip)
        tail = w.readframes(keep_frames)

    with wave.open(str(dst), "wb") as wo:
        wo.setnchannels(nch)
        wo.setsampwidth(sw)
        wo.setframerate(sr)
        wo.writeframes(tail)


def main():
    for cat, json_path in JSON_MAP.items():
        if not json_path.exists():
            raise FileNotFoundError(f"JSON 不存在: {json_path}")

        dur_map = load_duration_map(json_path)
        raw_dir = RAW_ROOT / cat
        out_dir = OUT_ROOT / cat
        out_dir.mkdir(parents=True, exist_ok=True)

        wavs = sorted(raw_dir.glob("*.wav"))
        print(f"\n[{cat}] {len(wavs)} 个文件  ({json_path.name} → no_ring/{cat})")

        ok = 0
        for i, src in enumerate(wavs):
            if src.name not in dur_map:
                raise KeyError(f"{cat}/{src.name} 在 {json_path.name} 中找不到对应 duration")

            trim_one(src, out_dir / src.name, dur_map[src.name])
            ok += 1
            if (i + 1) % 50 == 0:
                print(f"  已处理 {i+1}/{len(wavs)}")

        print(f"  完成 {ok}/{len(wavs)} ✓")

    print(f"\n全部完成。输出目录: {OUT_ROOT}")


if __name__ == "__main__":
    main()
