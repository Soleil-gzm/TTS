"""按 JSON 里的 duration 字段，从 wav 末尾往前切，保留最后 duration 秒。

用法:
    cd /home/zimeng/work/projects/TTS/service
    # 用默认路径（项目内当前约定路径）
    python3 preprocess/trim_no_ring_tail.py

    # 或自定义输入/输出根目录
    python3 preprocess/trim_no_ring_tail.py \
        --raw-root /path/to/split \
        --out-root /path/to/no_ring \
        --real-json /path/to/真人接听.json \
        --fake-json /path/to/语音助手接听.json

输入布局（自动识别，可有无 left/ 子目录）:
    {raw_root}/real/left/*.wav   或   {raw_root}/real/*.wav
    {raw_root}/fake/left/*.wav   或   {raw_root}/fake/*.wav

输出布局:
    {out_root}/real/*.wav
    {out_root}/fake/*.wav

规则:
    - 以 wav 文件名为 key 查 JSON 里的 duration（秒）
    - 从最后往前保留 duration 长度，开头部分（响铃/振铃段）丢弃
    - 数据不匹配时直接报错，不静默通过
    - 零第三方依赖，仅用 stdlib wave
"""
import argparse
import json
import wave
from pathlib import Path

# 默认路径（项目约定）
DEFAULT_RAW_ROOT = Path("/home/zimeng/work/projects/TTS/dataset/load_val/seed_42_zip/split")
DEFAULT_OUT_ROOT = Path("/home/zimeng/work/projects/TTS/dataset/data_left_no_ring")
DEFAULT_REAL_JSON = Path("/home/zimeng/work/projects/TTS/dataset/load_val/真人接听.json")
DEFAULT_FAKE_JSON = Path("/home/zimeng/work/projects/TTS/dataset/load_val/语音助手接听.json")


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


def resolve_cat_dir(cat_root: Path) -> Path:
    """定位某一类（real/fake）下的 wav 目录。

    优先取 cat_root/left；若不存在则退化为 cat_root 本身。
    """
    left = cat_root / "left"
    if left.is_dir():
        return left
    if cat_root.is_dir():
        return cat_root
    raise FileNotFoundError(f"类别目录不存在: {cat_root} 或 {left}")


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
                    f"{src.name}: wav 实际时长 {total_sec:.3f}s 远短于 JSON duration {duration_sec:.3f}"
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


def process_category(cat: str, raw_root: Path, out_root: Path, json_path: Path) -> None:
    """处理一个类别（real 或 fake）。"""
    if not json_path.exists():
        raise FileNotFoundError(f"JSON 不存在: {json_path}")

    dur_map = load_duration_map(json_path)
    cat_root = raw_root / cat
    wav_dir = resolve_cat_dir(cat_root)

    out_dir = out_root / cat
    out_dir.mkdir(parents=True, exist_ok=True)

    wavs = sorted(wav_dir.glob("*.wav"))
    print(f"\n[{cat}] {len(wavs)} 个文件  ({wav_dir} → {out_dir})")

    if not wavs:
        print("  (无文件，跳过)")
        return

    ok = 0
    for i, src in enumerate(wavs):
        if src.name not in dur_map:
            raise KeyError(f"{cat}/{src.name} 在 {json_path.name} 中找不到对应 duration")

        trim_one(src, out_dir / src.name, dur_map[src.name])
        ok += 1
        if (i + 1) % 50 == 0:
            print(f"  已处理 {i+1}/{len(wavs)}")

    print(f"  完成 {ok}/{len(wavs)} ✓")


def main():
    ap = argparse.ArgumentParser(description="按 JSON duration 从 wav 末尾往前切")
    ap.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT,
                    help=f"输入根目录，下面应有 real/ fake/ 子目录（可再含 left/），默认: {DEFAULT_RAW_ROOT}")
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT,
                    help=f"输出根目录，下面写 real/ fake/，默认: {DEFAULT_OUT_ROOT}")
    ap.add_argument("--real-json", type=Path, default=DEFAULT_REAL_JSON,
                    help=f"real 类 JSON，默认: {DEFAULT_REAL_JSON}")
    ap.add_argument("--fake-json", type=Path, default=DEFAULT_FAKE_JSON,
                    help=f"fake 类 JSON，默认: {DEFAULT_FAKE_JSON}")
    args = ap.parse_args()

    process_category("real", args.raw_root, args.out_root, args.real_json)
    process_category("fake", args.raw_root, args.out_root, args.fake_json)

    print(f"\n全部完成。输出目录: {args.out_root}")


if __name__ == "__main__":
    main()
