"""数据集划分脚本：基于 manifest jsonl，按"文件"哈希切 train / val / test。

为什么基于 manifest 而不是直接扫 wav 目录：
  1. manifest 里已经有 VAD 标注的有效语音段（segments[0].start_sec），
     切分后训练/评估时可以直接从有效语音起点开始滑窗，避免切到静音/彩铃。
  2. 切分单位 = manifest 里的 file_name（而非窗口），同一条音频永远落在同一 split，
     杜绝数据泄漏。

输入（你现有管线产出的 manifest）：
  manifest_fake.jsonl   每行: {"file_name": "x.wav", "category": "fake", "duration_sec": 5.2, "segments": [...]}
  manifest_real.jsonl   同上，category=real

输出（默认写到 <out_dir>/）：
  train_fake.jsonl  train_real.jsonl   # 70% 切出的文件（按类别分开，runner 直接读）
  val_fake.jsonl    val_real.jsonl     # 15%
  test_fake.jsonl   test_real.jsonl    # 15%
  manifest_split.json  # 切分记录（哪些文件去了哪个 split，方便复现）

用法：
  python prepare_splits.py \
      --fake_manifest  ../dataset/tts/manifest_fake_webrtcvad.jsonl \
      --real_manifest  ../dataset/tts/manifest_real_webrtcvad.jsonl \
      --out_dir       ../dataset/tts_splits
"""
import argparse
import hashlib
import json
from pathlib import Path


def _file_hash(name: str) -> int:
    """用文件名稳定打散（与目录遍历顺序无关），保证同一文件每次分到同一 split。"""
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16)


def load_manifest(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            # 跳过没有有效语音段的（VAD 没切出人声的文件）
            if not entry.get("segments"):
                continue
            rows.append(entry)
    return rows


def split_rows(rows: list[dict], train_r: float, val_r: float) -> tuple[list, list, list]:
    """按 file_name 哈希切分，可复现、不依赖随机种子。"""
    train, val, test = [], [], []
    for r in rows:
        h = _file_hash(r["file_name"])
        r_val = (h % 10000) / 10000.0
        if r_val < train_r:
            train.append(r)
        elif r_val < train_r + val_r:
            val.append(r)
        else:
            test.append(r)
    return train, val, test


def write_jsonl(rows: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake_manifest", required=True, help="fake 类 manifest jsonl")
    ap.add_argument("--real_manifest", required=True, help="real 类 manifest jsonl")
    ap.add_argument("--out_dir", required=True, help="输出目录（train/val/test jsonl 写到这里）")
    ap.add_argument("--train", type=float, default=0.7)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    args = ap.parse_args()

    if abs(args.train + args.val + args.test - 1.0) > 1e-6:
        raise ValueError(f"train+val+test 必须等于 1.0，当前 {args.train + args.val + args.test}")

    fake_rows = load_manifest(args.fake_manifest)
    real_rows = load_manifest(args.real_manifest)
    print(f"读入: fake={len(fake_rows)} 条, real={len(real_rows)} 条（已剔除无 VAD 段的）")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_names = ["train", "val", "test"]

    # ---- 分别对 fake / real 切分（保持类别比例）----
    fake_splits = split_rows(fake_rows, args.train, args.val)
    real_splits = split_rows(real_rows, args.train, args.val)

    manifest_record = {"ratios": {"train": args.train, "val": args.val, "test": args.test},
                       "fake": {}, "real": {}}
    for split_idx, split_name in enumerate(split_names):
        manifest_record["fake"][split_name] = [r["file_name"] for r in fake_splits[split_idx]]
        manifest_record["real"][split_name] = [r["file_name"] for r in real_splits[split_idx]]

    # ---- 按类别分别写出 jsonl（runner 直接读，不用再拆）----
    print(f"\n切分结果（单位：原始音频文件）:")
    print(f"  {'':12} {'train':>8} {'val':>8} {'test':>8}")

    for label, splits in [("fake", fake_splits), ("real", real_splits)]:
        counts = []
        for split_idx, split_name in enumerate(split_names):
            rows = splits[split_idx]
            write_jsonl(rows, out_dir / f"{split_name}_{label}.jsonl")
            counts.append(len(rows))
        print(f"  {label:12} {counts[0]:>8} {counts[1]:>8} {counts[2]:>8}")

    with open(out_dir / "manifest_split.json", "w", encoding="utf-8") as f:
        json.dump(manifest_record, f, ensure_ascii=False, indent=2)

    print(f"\n输出目录: {out_dir}")
    print(f"  train_fake.jsonl  train_real.jsonl")
    print(f"  val_fake.jsonl    val_real.jsonl")
    print(f"  test_fake.jsonl   test_real.jsonl")
    print(f"  manifest_split.json（切分记录，方便复现）")


if __name__ == "__main__":
    main()
