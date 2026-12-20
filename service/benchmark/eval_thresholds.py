"""阈值扫描评估：读 benchmark 产出的 samples.jsonl，扫不同阈值算 P/R/FPR。

为什么需要这个脚本：
  runner.py 跑一遍产出每条音频的 (gt_label, fake_prob)，但 threshold=0.5 是写死的。
  本脚本不重复推理，只对同一份概率数据做"离线阈值扫描"——
  找"误报率 < 你能接受的值"前提下召回率最高的那个 θ。

输入（benchmark 一次运行的日志目录）：
  logs/benchmark_tts/<timestamp>_<model>_win<window>/
      samples.jsonl    # 每行: {"gt_label": "fake"/"real", "fake_prob": 0.93, ...}
      summary.json     # 可选，用于打印对照

输出：
  1. 阈值对照表（终端打印 + 写到 run_dir/threshold_report.csv）
  2. ROC-AUC（与阈值无关的模型整体质量）
  3. 存疑区占比（介于 suspect_lower 和 suspect_upper 之间的样本比例）

用法：
  cd /home/zimeng/work/projects/TTS/service/benchmark
  python eval_thresholds.py --run_dir ../../logs/benchmark_tts/20261221_143000_wav2vec2_win4_0

  # 自定义扫描点和存疑区
  python eval_thresholds.py --run_dir <dir> \
      --thetas 0.5 0.7 0.9 0.95 0.99 0.995 0.999 \
      --suspect_lower 0.5 --suspect_upper 0.99

  # 也可以直接跑两条命令合并 fake+real 的 samples（如果 runner 分两次跑）
  python eval_thresholds.py --sample_files logs/run_fake/samples.jsonl logs/run_real/samples.jsonl
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load_samples(run_dir: str | None, sample_files: list[str]) -> list[dict]:
    """从 run_dir 或显式 sample_files 读样本。"""
    rows = []
    if run_dir:
        p = Path(run_dir) / "samples.jsonl"
        if not p.exists():
            raise FileNotFoundError(f"找不到 {p}")
        sample_files = [str(p)]

    for sf in sample_files:
        with open(sf, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                # 跳过推理失败的条目
                if "fake_prob" not in entry or "gt_label" not in entry:
                    continue
                rows.append(entry)

    if not rows:
        raise ValueError("没有读到任何有效样本（检查 samples.jsonl 字段）")
    return rows


def compute_auc(labels: np.ndarray, probs: np.ndarray) -> float:
    """手写 ROC-AUC（不依赖 sklearn，避免装包）。labels: 1=fake, 0=real。"""
    # Mann-Whitney U 统计量
    pos = probs[labels == 1]
    neg = probs[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # 每对 (pos, neg)：pos 得分 > neg 得分记 1，相等记 0.5
    wins = 0.0
    for p in pos:
        wins += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return wins / (len(pos) * len(neg))


def evaluate_at_threshold(labels: np.ndarray, probs: np.ndarray, theta: float) -> dict:
    """在指定阈值 θ 下算混淆矩阵和指标。"""
    preds = (probs >= theta).astype(int)   # 1 = 判为 fake

    tp = int(np.sum((preds == 1) & (labels == 1)))
    fn = int(np.sum((preds == 0) & (labels == 1)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    tn = int(np.sum((preds == 0) & (labels == 0)))

    recall = tp / (tp + fn) if (tp + fn) else 0.0           # 真 TTS 被抓到的比例
    precision = tp / (tp + fp) if (tp + fp) else 0.0         # 报警中真 TTS 占比
    fpr = fp / (fp + tn) if (fp + tn) else 0.0               # 真人被冤枉的比例
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / (tp + fn + fp + tn)

    return {
        "theta": theta, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "recall": round(recall, 4), "precision": round(precision, 4),
        "fpr": round(fpr, 6), "f1": round(f1, 4), "accuracy": round(accuracy, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=None,
                    help="benchmark 一次运行的日志目录（含 samples.jsonl）")
    ap.add_argument("--sample_files", nargs="*", default=None,
                    help="显式指定 samples.jsonl 路径列表（分 fake/real 跑两次时用）")
    ap.add_argument("--thetas", nargs="*", type=float,
                    default=[0.5, 0.7, 0.9, 0.95, 0.99, 0.995, 0.999],
                    help="要扫描的阈值列表")
    ap.add_argument("--suspect_lower", type=float, default=0.5,
                    help="存疑区下沿：P(fake) > lower 且 < upper 转人工")
    ap.add_argument("--suspect_upper", type=float, default=0.99,
                    help="存疑区上沿：P(fake) >= upper 直接判 TTS")
    args = ap.parse_args()

    if not args.run_dir and not args.sample_files:
        raise SystemExit("必须提供 --run_dir 或 --sample_files")

    rows = load_samples(args.run_dir, args.sample_files or [])
    print(f"读到 {len(rows)} 条样本")

    # ---- 组装 labels / probs ----
    # gt_label: "fake" / "real" → label 1 / 0
    labels = np.array([1 if r["gt_label"] == "fake" else 0 for r in rows])
    probs = np.array([float(r["fake_prob"]) for r in rows])

    n_fake = int((labels == 1).sum())
    n_real = int((labels == 0).sum())
    print(f"  真 TTS (fake): {n_fake} 条")
    print(f"  真人   (real): {n_real} 条")

    # ---- 模型整体质量（与阈值无关）----
    auc = compute_auc(labels, probs)
    print(f"\nROC-AUC（整体区分能力，1.0=完美）: {auc:.4f}")

    # ---- 逐阈值扫描 ----
    print(f"\n{'θ':>8} {'召回率':>8} {'精确率':>8} {'误报率':>10} {'F1':>8} {'准确率':>8}  混淆矩阵(TP/FN/FP/TN)")
    print("-" * 80)

    results = []
    for theta in args.thetas:
        m = evaluate_at_threshold(labels, probs, theta)
        results.append(m)
        print(f"{m['theta']:>8.3f} {m['recall']:>8.4f} {m['precision']:>8.4f} "
              f"{m['fpr']:>10.6f} {m['f1']:>8.4f} {m['accuracy']:>8.4f}  "
              f"TP={m['TP']} FN={m['FN']} FP={m['FP']} TN={m['TN']}")

    # ---- 存疑区占比 ----
    in_suspect = np.sum((probs > args.suspect_lower) & (probs < args.suspect_upper))
    print(f"\n存疑区（P(fake) ∈ ({args.suspect_lower}, {args.suspect_upper})）: "
          f"{in_suspect}/{len(rows)} = {in_suspect/len(rows):.2%} 需转人工复核")

    # ---- 找推荐阈值：FPR <= 0.001（即真人误报率 < 0.1%）下召回率最高的 θ ----
    target_fpr = 0.001
    candidates = [m for m in results if m["fpr"] <= target_fpr]
    if candidates:
        best = max(candidates, key=lambda m: m["recall"])
        print(f"\n推荐工作阈值（FPR <= {target_fpr} 下召回率最高）:")
        print(f"  θ = {best['theta']}  →  召回率={best['recall']:.4f}, "
              f"精确率={best['precision']:.4f}, 误报率={best['fpr']:.6f}")
    else:
        print(f"\n[warn] 没有任何阈值满足 FPR <= {target_fpr}，请放宽要求或检查数据")

    # ---- 写 CSV 报告 ----
    out_dir = Path(args.run_dir) if args.run_dir else Path.cwd()
    csv_path = out_dir / "threshold_report.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\n阈值对照表已写到: {csv_path}")


if __name__ == "__main__":
    main()
