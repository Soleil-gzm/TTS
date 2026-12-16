"""批量拆声道：把 raw 立体声 wav 拆成 left / right 两个单声道 wav。

用法:
    cd /home/zimeng/work/projects/TTS/service
    python -m preprocess.split_channels

输出结构:
    dataset/load_val/split/
      real/
        left/   ← 左声道（机器人合成音）
        right/  ← 右声道（客户真人）
      fake/
        left/
        right/

保留原始采样率（8k），单声道。后续测试时直接读对应文件夹，
不用再拆声道。VAD 截 4 秒窗由 preprocess_wav() 在测试时再做。
"""
from pathlib import Path

import soundfile as sf
import numpy as np

RAW_ROOT = Path("/home/zimeng/work/projects/TTS/dataset/load_val")
SPLIT_ROOT = RAW_ROOT / "split"

# raw_real / raw_fake → split/real / split/fake
CATEGORY_MAP = {
    "raw_real": "real",
    "raw_fake": "fake",
}


def split_one(src: Path, out_dir_left: Path, out_dir_right: Path) -> None:
    """读一个立体声 wav，左右声道分别存成单声道 wav。"""
    x, sr = sf.read(str(src), dtype="float32", always_2d=True)
    if x.ndim != 2 or x.shape[1] != 2:
        # 不是立体声，跳过（或直接存）
        print(f"  跳过（非立体声 shape={x.shape}）: {src.name}")
        return

    left = x[:, 0]
    right = x[:, 1]

    sf.write(str(out_dir_left / src.name), left, sr)
    sf.write(str(out_dir_right / src.name), right, sr)


def main():
    for raw_dir_name, cat in CATEGORY_MAP.items():
        raw_dir = RAW_ROOT / raw_dir_name
        if not raw_dir.exists():
            print(f"目录不存在，跳过: {raw_dir}")
            continue

        out_left = SPLIT_ROOT / cat / "left"
        out_right = SPLIT_ROOT / cat / "right"
        out_left.mkdir(parents=True, exist_ok=True)
        out_right.mkdir(parents=True, exist_ok=True)

        wavs = sorted(raw_dir.glob("*.wav"))
        print(f"\n[{cat}] {len(wavs)} 个文件  ({raw_dir.name} → split/{cat}/{{left,right}})")

        for i, src in enumerate(wavs):
            split_one(src, out_left, out_right)
            if (i + 1) % 20 == 0:
                print(f"  已处理 {i+1}/{len(wavs)}")

        print(f"  完成 ✓")

    print(f"\n全部完成。输出目录: {SPLIT_ROOT}")


if __name__ == "__main__":
    main()
