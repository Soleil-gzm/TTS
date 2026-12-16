"""批量评测：遍历 split 数据集 → preprocess_wav → 适配器打分 → 输出 CSV + 分布统计。

用法:
    cd /home/zimeng/work/projects/TTS/service
    python -m preprocess.eval_batch wav2vec2          # 只测 wav2vec2-base
    python -m preprocess.eval_batch ishiki             # 只测 ishiki-318M
    python -m preprocess.eval_batch both               # 两个模型都测（默认）

输出:
    service/eval_output/
      {model_name}_scores.csv     # 每条的打分记录
      {model_name}_summary.txt     # fake_prob 分布统计（mean/median/min/max + 各类对比）
"""
import csv
import sys
from pathlib import Path

import numpy as np

# 让 preprocess_wav 直接处理单声道 wav（不再做选道，声道已拆好）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preprocess.audio_preprocess import preprocess_wav  # noqa: E402

SPLIT_ROOT = Path("/home/zimeng/work/projects/TTS/dataset/load_val/split")
OUTPUT_DIR = Path("/home/zimeng/work/projects/TTS/service/eval_output")

# 评测目录映射：每个类别对应哪个文件夹
#   real/right = 客户真人声道（应判 real，fake_prob 低）
#   fake/left  = 机器人 TTS 合成音声道（应判 fake，fake_prob 高）
EVAL_DIRS = {
    "real": SPLIT_ROOT / "real" / "right",
    "fake": SPLIT_ROOT / "fake" / "right",
}


def run_eval(adapter, model_name: str) -> None:
    """遍历所有评测目录，逐条打分，写 CSV + 统计。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / f"{model_name}_scores.csv"
    summary_path = OUTPUT_DIR / f"{model_name}_summary.txt"

    rows = []
    for label, data_dir in EVAL_DIRS.items():
        if not data_dir.exists():
            print(f"  目录不存在，跳过: {data_dir}")
            continue

        wavs = sorted(data_dir.glob("*.wav"))
        print(f"\n[{model_name}] {label}: {len(wavs)} 条 ({data_dir.name}/)")

        for i, p in enumerate(wavs):
            r = preprocess_wav(str(p))
            fake_prob = adapter.predict(r.wav)
            rows.append({
                "label": label,           # real / fake（ground truth）
                "file": p.name,
                "fake_prob": round(fake_prob, 6),
                "vad_start_s": round(r.vad_start / 16000, 2),
                "duration_s": r.duration,
                "short_sample": r.short_sample,
            })
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(wavs)}")

    # 写 CSV
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV 已写: {csv_path}")

    # 写统计
    _write_summary(rows, summary_path, model_name)
    print(f"统计已写: {summary_path}")


def _write_summary(rows: list[dict], path: Path, model_name: str) -> None:
    """按 label 分组统计 fake_prob 分布，算 AUC 粗略估计。"""
    real_probs = np.array([r["fake_prob"] for r in rows if r["label"] == "real"])
    fake_probs = np.array([r["fake_prob"] for r in rows if r["label"] == "fake"])

    def stats(arr: np.ndarray, name: str) -> str:
        if len(arr) == 0:
            return f"  {name}: (空)"
        return (
            f"  {name} (n={len(arr)}):\n"
            f"    mean   = {arr.mean():.4f}\n"
            f"    median = {np.median(arr):.4f}\n"
            f"    min    = {arr.min():.4f}\n"
            f"    max    = {arr.max():.4f}\n"
            f"    std    = {arr.std():.4f}"
        )

    # 粗略 AUC：fake_prob 比某 real 高的概率
    # AUC = P(fake_prob > real_prob)
    if len(real_probs) > 0 and len(fake_probs) > 0:
        # 为了效率，采样计算
        n_sample = min(200, len(real_probs), len(fake_probs))
        rp = np.random.choice(real_probs, n_sample, replace=False)
        fp = np.random.choice(fake_probs, n_sample, replace=False)
        auc = float((fp[:, None] > rp[None, :]).mean())
    else:
        auc = float("nan")

    # 几个阈值的 Precision / Recall
    thr_lines = []
    for thr in [0.5, 0.7, 0.85, 0.9, 0.95]:
        tp = int((fake_probs >= thr).sum())
        fp = int((real_probs >= thr).sum())
        fn = int((fake_probs < thr).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        thr_lines.append(f"    θ={thr:.2f}: Precision={prec:.3f}  Recall={rec:.3f}  (误杀真人={fp}/{len(real_probs)})")

    content = (
        f"=== {model_name} 评测统计 ===\n\n"
        f"{stats(real_probs, 'real (真人接听, 应低分)')}\n\n"
        f"{stats(fake_probs, 'fake (TTS合成, 应高分)')}\n\n"
        f"粗略 AUC (fake > real): {auc:.4f}\n\n"
        f"阈值扫描:\n" + "\n".join(thr_lines) + "\n"
    )

    with open(path, "w") as f:
        f.write(content)
    print(f"\n{content}")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "both"

    if which in ("both", "wav2vec2"):
        from adapters.wav2vec2_base import Wav2Vec2BaseAdapter
        a = Wav2Vec2BaseAdapter()
        a.load()
        run_eval(a, a.name)

    if which in ("both", "ishiki"):
        from adapters.ishiki_deepfake import IshikiDeepfakeAdapter
        a = IshikiDeepfakeAdapter()
        a.load()
        run_eval(a, a.name)


if __name__ == "__main__":
    main()
