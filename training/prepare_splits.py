"""数据集划分脚本：按"文件"分组切 train / val / test，杜绝数据泄漏。

为什么按文件切而不是按窗口切：
  同一条 TTS 音频的多个窗口如果一半在训练、一半在测试，
  模型会记住"这条音频的声学指纹"，测试准确率虚高、上线翻车。
  所以：切分单位 = 原始音频文件，窗口是训练时再切的。

目录约定（输入）：
  <root>/
    fake/   *.wav     # TTS 合成语音
    real/   *.wav     # 真人语音

输出（默认写到 <root>/splits/）：
  splits/
    train/  fake/*.wav  real/*.wav     # 70% 文件
    val/    fake/*.wav  real/*.wav      # 15% 文件
    test/   fake/*.wav  real/*.wav      # 15% 文件
    manifest.json                        # 划分记录（哪些文件去了哪个 split）

用法：
  python prepare_splits.py --root /path/to/dataset
  python prepare_splits.py --root /path/to/dataset --train 0.7 --val 0.15 --test 0.15
  python prepare_splits.py --root /path/to/dataset --seed 42 --copy   # 默认硬链接
"""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}


def _list_audio(folder: Path) -> list[Path]:
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXTS])


def _hash_seed(name: str) -> int:
    """用文件名稳定打散（不依赖随机库），保证同一文件每次分到同一 split。"""
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16)


def split_files(files: list[Path], train_r: float, val_r: float):
    """按文件哈希稳定切分，不依赖全局随机种子（可复现）。"""
    train, val, test = [], [], []
    for f in files:
        # 用文件内容哈希的前 8 位决定归属，与目录遍历顺序无关
        h = _hash_seed(f.name)
        r = (h % 10000) / 10000.0  # [0, 1)
        if r < train_r:
            train.append(f)
        elif r < train_r + val_r:
            val.append(f)
        else:
            test.append(f)
    return train, val, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="数据集根目录（含 fake/ real/ 子目录）")
    ap.add_argument("--out", default=None, help="输出目录，默认 <root>/splits")
    ap.add_argument("--train", type=float, default=0.7)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--copy", action="store_true",
                    help="默认硬链接（不占空间）；加 --copy 则复制文件")
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out) if args.out else root / "splits"

    # ---- 校验目录 ----
    fake_dir, real_dir = root / "fake", root / "real"
    if not fake_dir.is_dir() or not real_dir.is_dir():
        raise FileNotFoundError(f"需要 {fake_dir} 和 {real_dir} 两个子目录")

    fake_files = _list_audio(fake_dir)
    real_files = _list_audio(real_dir)
    print(f"发现: fake={len(fake_files)} 条, real={len(real_files)} 条")

    if abs(args.train + args.val + args.test - 1.0) > 1e-6:
        raise ValueError(f"train+val+test 必须等于 1.0，当前 {args.train + args.val + args.test}")

    # ---- 按文件分组切分 ----
    fake_split = split_files(fake_files, args.train, args.val)
    real_split = split_files(real_files, args.train, args.val)

    # ---- 落盘 ----
    manifest = {"ratios": {"train": args.train, "val": args.val, "test": args.test},
                "fake": {}, "real": {}}
    split_names = ["train", "val", "test"]

    for label, files_split in [("fake", fake_split), ("real", real_split)]:
        for split_name, files in zip(split_names, files_split):
            dst_dir = out / split_name / label
            dst_dir.mkdir(parents=True, exist_ok=True)
            manifest[label][split_name] = [f.name for f in files]

            for src in files:
                dst = dst_dir / src.name
                if dst.exists():
                    continue
                try:
                    if args.copy:
                        shutil.copy2(src, dst)
                    else:
                        # 硬链接：同一文件不占双倍空间，删除一边不影响另一边
                        dst.hardlink_to(src)
                except OSError:
                    # 跨盘无法硬链接时自动退回复制
                    shutil.copy2(src, dst)

    # ---- 打印结果 ----
    print(f"\n划分结果（单位：原始音频文件）:")
    print(f"  {'':8} {'train':>8} {'val':>8} {'test':>8}")
    for label in ("fake", "real"):
        counts = [len(manifest[label][s]) for s in split_names]
        print(f"  {label:8} {counts[0]:>8} {counts[1]:>8} {counts[2]:>8}")

    with open(out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n输出目录: {out}")
    print(f"划分记录: {out / 'manifest.json'}")
    print(f"\n下一步: 训练脚本用 --train_dir {out}/train --test_dir {out}/val")


if __name__ == "__main__":
    main()
