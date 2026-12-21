"""05_split：按 (cat, cluster_tag) 分层把 subset_500 切到 train/val/test。

用法（先 conda activate tts-env）:
    cd /home/zimeng/work/projects/TTS/service/preprocess
    python 05_split_dataset.py                # 按 pipeline_config.yaml 跑
    python 05_split_dataset.py --run           # 无视 enabled 强制跑
    python 05_split_dataset.py --print-config # 只打印配置不跑

拆分规则（关键）:
    - 输入: cluster_dir/subset_{cat}_500.jsonl（04 的产出）
    - 在 (category, cluster_tag) 组内做分层切分，保证每个说话人簇在
      train/val/test 都有代表，避免"同簇全部进 train"的泄漏
    - 比例: train/val/test = 80/10/10（每类独立计算）
    - wav 用 hardlink 落到 out_dir/{split}/{cat}/，不占双倍磁盘

输出:
    out_dir/
      train/{cat}/*.wav
      val/{cat}/*.wav
      test/{cat}/*.wav
      manifests/
        train.jsonl   # 含 category / cluster_tag / rel_path / split
        val.jsonl
        test.jsonl
      split_summary.json

只读保护:
    - 源 wav 不修改，hardlink 只是引用
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

DEFAULT_CONFIG_PATH = Path(__file__).parent / "pipeline_config.yaml"


def load_cfg(step: str, config_path: Path | None = None) -> dict:
    import yaml
    path = config_path or DEFAULT_CONFIG_PATH
    return yaml.safe_load(path.read_text(encoding="utf-8"))[step]


def load_subset(cluster_dir: Path, cat: str) -> list[dict]:
    """读 subset_{cat}_500.jsonl，返回 records 列表。"""
    p = cluster_dir / f"subset_{cat}_500.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"没找到 {p}，请先跑 04_cluster_speakers.py")
    recs = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def stratified_split(records: list[dict], ratios=(0.8, 0.1, 0.1), seed: int = 42):
    """按 cluster_tag 组内分层切 train/val/test。

    Returns: {"train": [...], "val": [...], "test": [...]}
    """
    rng = np.random.default_rng(seed)
    # 按 cluster_tag 分组
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(r["cluster_tag"], []).append(r)

    out = {"train": [], "val": [], "test": []}
    for tag, items in groups.items():
        idx = np.arange(len(items))
        rng.shuffle(idx)
        n = len(items)
        n_train = int(round(n * ratios[0]))
        n_val = int(round(n * ratios[1]))
        # 边界：保证 val+test ≤ n
        n_val = min(n_val, n - n_train)
        n_test = n - n_train - n_val
        out["train"].extend([items[i] for i in idx[:n_train]])
        out["val"].extend([items[i] for i in idx[n_train:n_train + n_val]])
        out["test"].extend([items[i] for i in idx[n_train + n_val:]])
    # 打乱顺序（组内分完后混一下，避免 manifest 里同簇聚在一起）
    for k in out:
        rng.shuffle(out[k])
    return out


def hardlink(src: Path, dst: Path):
    """hardlink，已存在则跳过。"""
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except FileExistsError:
        pass


def run(cfg):
    cluster_dir = Path(cfg["cluster_dir"])
    data_root = Path(cfg["data_root"])  # wav 源根目录
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cats = cfg.get("categories", ["fake", "real"])
    ratios = (cfg.get("train_ratio", 0.8), cfg.get("val_ratio", 0.1), cfg.get("test_ratio", 0.1))
    seed = int(cfg.get("seed", 42))

    manifests_dir = out_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    summary = {}

    # 每个 split 独立写 manifest
    manifest_files = {
        split: (manifests_dir / f"{split}.jsonl").open("w", encoding="utf-8")
        for split in ("train", "val", "test")
    }

    for cat in cats:
        recs = load_subset(cluster_dir, cat)
        splits = stratified_split(recs, ratios=ratios, seed=seed)
        print(f"\n=== [{cat}] 总 {len(recs)} 条 ===")

        for split, items in splits.items():
            print(f"  {split}: {len(items)} 条")
            for r in items:
                src = data_root / r["rel_path"]
                # hardlink 落到 out_dir/{split}/{cat}/{file_name}
                dst = out_dir / split / cat / r["file_name"]
                hardlink(src, dst)
                manifest_files[split].write(json.dumps({
                    "category": cat,
                    "file_name": r["file_name"],
                    "cluster_tag": r["cluster_tag"],
                    "cluster_id": r["cluster_id"],
                    "rel_path": f"{split}/{cat}/{r['file_name']}",
                    "split": split,
                }, ensure_ascii=False) + "\n")

        summary[cat] = {
            "total": len(recs),
            "train": len(splits["train"]),
            "val": len(splits["val"]),
            "test": len(splits["test"]),
        }

    for f in manifest_files.values():
        f.close()

    # 汇总
    total = {k: sum(summary[c][k] for c in cats) for k in ("train", "val", "test")}
    summary["total"] = total
    summary_path = out_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n汇总: train={total['train']} val={total['val']} test={total['test']}")
    print(f"输出目录: {out_dir}")


def main():
    ap = argparse.ArgumentParser(description="05_split：分层切 train/val/test")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--run", action="store_true", help="无视 enabled 强制跑")
    ap.add_argument("--print-config", action="store_true")
    args = ap.parse_args()

    config_path = Path(args.config) if args.config else None
    cfg = load_cfg("step_05_split", config_path=config_path)
    print(f"配置文件: {config_path or DEFAULT_CONFIG_PATH}")
    print("配置:", json.dumps(cfg, ensure_ascii=False, indent=2))
    if args.print_config:
        return
    if not cfg.get("enabled") and not args.run:
        print("enabled=false，跳过。加 --run 跑。")
        return
    run(cfg)


if __name__ == "__main__":
    main()
