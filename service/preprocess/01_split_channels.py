"""01_split：拆声道，把 raw 立体声 wav 拆成 left / right 两个单声道 wav。

用法（先 conda activate tts-env，再直接 python）:
    cd /home/zimeng/work/projects/TTS/service/preprocess
    python 01_split_channels.py                # 按 pipeline_config.json 跑
    python 01_split_channels.py --run           # 强制跑（无视 enabled 开关）
    python 01_split_channels.py --print-config  # 只打印生效配置，不跑

输出结构（由配置 out_root 决定）:
    {out_root}/
      real/
        left/   ← 左声道
        right/  ← 右声道
      fake/
        left/
        right/
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

CONFIG_PATH = Path(__file__).parent / "pipeline_config.yaml"


def load_cfg(step: str) -> dict:
    import yaml
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return cfg[step]


def split_one(src: Path, out_dir_left: Path, out_dir_right: Path) -> None:
    """读一个立体声 wav，左右声道分别存成单声道 wav。用 stdlib wave，零额外依赖。"""
    import wave
    with wave.open(str(src), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        nframes = w.getnframes()
        raw = w.readframes(nframes)
    if nch != 2:
        print(f"  跳过（非立体声 ch={nch}）: {src.name}")
        return
    if sw != 2:
        raise ValueError(f"{src.name}: 非 16bit PCM (sampwidth={sw})，不支持")

    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
    left = pcm.reshape(-1, 2)[:, 0]
    right = pcm.reshape(-1, 2)[:, 1]

    for data, d in ((left, out_dir_left), (right, out_dir_right)):
        with wave.open(str(d / src.name), "wb") as wo:
            wo.setnchannels(1)
            wo.setsampwidth(2)
            wo.setframerate(sr)
            wo.writeframes(data.astype(np.int16).tobytes())


def main():
    ap = argparse.ArgumentParser(description="01_split：拆声道")
    ap.add_argument("--run", action="store_true", help="无视 enabled 开关强制跑")
    ap.add_argument("--print-config", action="store_true", help="只打印配置不跑")
    args = ap.parse_args()

    cfg = load_cfg("step_01_split")
    print("配置:", json.dumps(cfg, ensure_ascii=False, indent=2))
    if args.print_config:
        return
    if not cfg.get("enabled") and not args.run:
        print("enabled=false，跳过。加 --run 强制跑。")
        return

    raw_root = Path(cfg["raw_root"])
    out_root = Path(cfg["out_root"])

    for raw_dir_name, cat in cfg["category_map"].items():
        raw_dir = raw_root / raw_dir_name
        if not raw_dir.exists():
            print(f"目录不存在，跳过: {raw_dir}")
            continue

        out_left = out_root / cat / "left"
        out_right = out_root / cat / "right"
        out_left.mkdir(parents=True, exist_ok=True)
        out_right.mkdir(parents=True, exist_ok=True)

        wavs = sorted(raw_dir.glob("*.wav"))
        print(f"\n[{cat}] {len(wavs)} 个文件  ({raw_dir.name} -> {cat}/{{left,right}})")

        for i, src in enumerate(wavs):
            split_one(src, out_left, out_right)
            if (i + 1) % 20 == 0:
                print(f"  已处理 {i+1}/{len(wavs)}")
        print(f"  完成 ✓")

    print(f"\n全部完成。输出目录: {out_root}")


if __name__ == "__main__":
    main()
