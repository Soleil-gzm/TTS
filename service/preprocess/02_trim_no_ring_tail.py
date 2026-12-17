"""02_no_ring：按 JSON 里的 duration 字段，从 wav 末尾往前切，保留最后 duration 秒。

用法（先 conda activate tts-env，再直接 python）:
    cd /home/zimeng/work/projects/TTS/service/preprocess
    python 02_trim_no_ring_tail.py                # 按 pipeline_config.json 跑
    python 02_trim_no_ring_tail.py --run          # 强制跑（无视 enabled）
    python 02_trim_no_ring_tail.py --print-config

规则:
    - 以 wav 文件名为 key 查 JSON 里的 duration（秒）
    - 从最后往前保留 duration 长度，开头部分（响铃/振铃段）丢弃
    - 数据不匹配时直接报错，不静默通过
    - 零第三方依赖，仅用 stdlib wave + numpy
"""
import argparse
import json
import wave
from pathlib import Path

import numpy as np

CONFIG_PATH = Path(__file__).parent / "pipeline_config.yaml"


def load_cfg(step: str) -> dict:
    import yaml
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return cfg[step]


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
    """定位某一类（real/fake）下的 wav 目录。优先 cat_root/left，否则 cat_root 本身。"""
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
            diff = duration_sec - total_sec
            if diff <= 1.0:
                print(f"  ⚠ {src.name}: wav {total_sec:.3f}s < JSON {duration_sec:.3f}s (差 {diff:.3f}s)，按 wav 全长保留")
                keep_frames = nframes
            else:
                raise RuntimeError(
                    f"{src.name}: wav 实际时长 {total_sec:.3f}s 远短于 JSON duration {duration_sec:.3f}"
                    f"（差 {diff:.3f}s），拒绝静默处理"
                )
        skip = nframes - keep_frames
        w.setpos(skip)
        tail = w.readframes(keep_frames)

    with wave.open(str(dst), "wb") as wo:
        wo.setnchannels(nch)
        wo.setsampwidth(sw)
        wo.setframerate(sr)
        wo.writeframes(tail)


def process_category(cat: str, raw_root: Path, out_root: Path, json_path: Path) -> None:
    if not json_path.exists():
        raise FileNotFoundError(f"JSON 不存在: {json_path}")
    dur_map = load_duration_map(json_path)
    cat_root = raw_root / cat
    wav_dir = resolve_cat_dir(cat_root)
    out_dir = out_root / cat
    out_dir.mkdir(parents=True, exist_ok=True)
    wavs = sorted(wav_dir.glob("*.wav"))
    print(f"\n[{cat}] {len(wavs)} 个文件  ({wav_dir} -> {out_dir})")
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
    ap = argparse.ArgumentParser(description="02_no_ring：按 JSON duration 从 wav 末尾往前切")
    ap.add_argument("--run", action="store_true", help="无视 enabled 开关强制跑")
    ap.add_argument("--print-config", action="store_true", help="只打印配置不跑")
    args = ap.parse_args()

    cfg = load_cfg("step_02_no_ring")
    print("配置:", json.dumps(cfg, ensure_ascii=False, indent=2))
    if args.print_config:
        return
    if not cfg.get("enabled") and not args.run:
        print("enabled=false，跳过。加 --run 强制跑。")
        return

    raw_root = Path(cfg["raw_root"])
    out_root = Path(cfg["out_root"])
    process_category("real", raw_root, out_root, Path(cfg["real_json"]))
    process_category("fake", raw_root, out_root, Path(cfg["fake_json"]))
    print(f"\n全部完成。输出目录: {out_root}")


if __name__ == "__main__":
    main()
