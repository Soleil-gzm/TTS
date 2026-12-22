"""benchmark 日志写入：每次运行一个目录，写 run_meta / samples / summary。

目录结构：
  logs/benchmark/<YYYYMMDD_HHMMSS>_<model_name>_win<window_sec>/
      run_meta.json    运行配置快照
      samples.jsonl    逐条明细
      summary.json     聚合统计
"""
import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

from metrics import metrics_from_preds, per_label_accuracy, roc_auc

DEFAULT_LOGS_ROOT = Path("/home/zimeng/work/projects/TTS/logs/benchmark")
DEFAULT_PROJECT_ROOT = Path("/home/zimeng/work/projects/TTS")


def _git_hash(project_root: Path) -> str:
    """获取当前 git commit hash，失败返回 unknown。"""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(project_root),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return out[:7]
    except Exception:
        return "unknown"


def _git_dirty(project_root: Path) -> bool:
    """检查工作区是否有未提交的改动。"""
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(project_root),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return bool(out)
    except Exception:
        return True


class LogWriter:
    """一次 benchmark 运行的日志写入器。"""

    def __init__(self, model_name: str, window_sec: float,
                 model_dir: str, device: str,
                 threshold: float,
                 manifest_paths: list[str], notes: str = "",
                 logs_root: Path | None = None,
                 project_root: Path | None = None):
        logs_root = logs_root or DEFAULT_LOGS_ROOT
        project_root = project_root or DEFAULT_PROJECT_ROOT
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")   # 加微秒，防同秒覆盖
        win_str = f"{window_sec:.2f}".replace(".", "_")
        self.run_id = f"{ts}_{model_name}_win{win_str}"
        self.run_dir = logs_root / self.run_id
        if self.run_dir.exists():
            raise FileExistsError(f"日志目录已存在，拒绝覆盖: {self.run_dir}")
        self.run_dir.mkdir(parents=True, exist_ok=False)

        self.run_meta = {
            "run_id": self.run_id,
            "timestamp": datetime.now().isoformat(),
            "model_name": model_name,
            "model_dir": model_dir,
            "device": device,
            "threshold": threshold,
            "window_sec": window_sec,
            "manifest_paths": manifest_paths,
            "notes": notes,
            "git_hash": _git_hash(project_root),
            "git_dirty": _git_dirty(project_root),
            "platform": platform.platform(),
            "python": platform.python_version(),
        }

        self._samples_file = self.run_dir / "samples.jsonl"
        self._samples_fp = open(self._samples_file, "w", encoding="utf-8")

    def write_sample(self, entry: dict) -> None:
        """写一条样本明细（jsonl 格式，每行一个 JSON）。"""
        self._samples_fp.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._samples_fp.flush()

    def finalize(self, samples: list[dict], num_samples: int,
                 fake_count: int, real_count: int) -> None:
        """运行结束：关闭文件、写 summary.json、补全 run_meta。"""
        self._samples_fp.close()

        # ---- 过滤 error 条目，只对有效样本统计 ----
        ok = [s for s in samples if "pred_label" in s and "correct" in s]
        num_errors = len(samples) - len(ok)

        self.run_meta["num_samples"] = len(ok)    # 有效样本数
        self.run_meta["num_errors"] = num_errors  # 推理失败数
        self.run_meta["fake_count"] = fake_count
        self.run_meta["real_count"] = real_count

        # ---- 计算聚合统计 ----
        def _stats(key: str) -> dict:
            vals = [s[key] for s in ok if s.get(key) is not None]
            if not vals:
                return {"mean": 0, "median": 0, "p95": 0, "max": 0}
            arr = np.array(vals)
            return {
                "mean": round(float(arr.mean()), 2),
                "median": round(float(np.median(arr)), 2),
                "p95": round(float(np.percentile(arr, 95)), 2),
                "max": round(float(arr.max()), 2),
            }

        # 准确率 / 混淆矩阵 / 分标签准确率：统一走 service/metrics.py，
        # 只对有效样本统计（推理失败的条目已在 ok 里被过滤掉）
        labels = [s["gt_label"] for s in ok]
        preds = [s["pred_label"] for s in ok]
        m = metrics_from_preds(labels, preds)
        accuracy = round(m["accuracy"], 4)

        tp, fn, fp, tn = m["tp"], m["fn"], m["fp"], m["tn"]
        per_label = per_label_accuracy(labels, preds)

        # raw_score 分布（按真值标签分组，用于校准阈值）
        fake_raw = [s["raw_score"] for s in ok
                    if s["gt_label"] == "fake" and s.get("raw_score") is not None]
        real_raw = [s["raw_score"] for s in ok
                    if s["gt_label"] == "real" and s.get("raw_score") is not None]

        # ROC-AUC：与阈值无关的整体区分能力，统一走 metrics.roc_auc（正类=fake）。
        # 只统计同时有 gt_label 和 fake_prob 的样本；单类运行（category=fake/real）
        # 时 AUC 无定义，写 null 并附原因，不静默填 0 也不中断运行。
        scored = [(s["gt_label"], s["fake_prob"]) for s in ok
                  if s.get("fake_prob") is not None]
        auc: float | None = None
        auc_note: str | None = None
        if not scored:
            auc_note = "没有任何样本带 fake_prob，无法计算 AUC"
        else:
            try:
                auc = round(roc_auc([x[0] for x in scored],
                                    [x[1] for x in scored]), 4)
            except ValueError as e:
                auc_note = str(e)

        def _raw_stats(vals: list[float]) -> dict:
            if not vals:
                return {"count": 0, "min": 0, "mean": 0, "max": 0, "p10": 0, "p90": 0}
            arr = np.array(vals)
            return {
                "count": len(vals),
                "min": round(float(arr.min()), 4),
                "mean": round(float(arr.mean()), 4),
                "max": round(float(arr.max()), 4),
                "p10": round(float(np.percentile(arr, 10)), 4),
                "p90": round(float(np.percentile(arr, 90)), 4),
            }

        summary = {
            "num_samples": len(ok),
            "num_errors": num_errors,
            "accuracy": accuracy,
            "roc_auc": auc,
            # 以下均为 fake（正类）口径，与训练侧 test_metrics.json 字段名保持一致
            "fake_precision": round(m["precision"], 4),  # 报警里真 fake 的占比
            "fake_recall": round(m["recall"], 4),        # 真 fake 里被抓到的占比
            "fake_f1": round(m["f1"], 4),
            "fpr": round(m["fpr"], 6),                   # 真人被误判成 fake 的比例
            "balanced_accuracy": round(m["balanced_accuracy"], 4),
            "confusion_matrix": {"TP": tp, "FN": fn, "FP": fp, "TN": tn},
            "phase_stats_ms": {
                "t_load": _stats("t_load_ms"),
                "t_preprocess": _stats("t_preprocess_ms"),
                "t_infer": _stats("t_infer_ms"),
                "t_total": _stats("t_total_ms"),
            },
            "per_label_accuracy": {
                "fake": round(per_label["fake"], 4),
                "real": round(per_label["real"], 4),
            },
            "raw_score_distribution": {
                "fake": _raw_stats(fake_raw),
                "real": _raw_stats(real_raw),
            },
        }
        if auc_note:
            summary["roc_auc_note"] = auc_note   # AUC 缺失时给出明确原因

        # ---- 写文件 ----
        with open(self.run_dir / "run_meta.json", "w", encoding="utf-8") as f:
            json.dump(self.run_meta, f, ensure_ascii=False, indent=2)
        with open(self.run_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(f"\n{'='*60}")
        print(f"运行完成: {self.run_id}")
        print(f"  样本数: {len(ok)} (fake={fake_count}, real={real_count})"
              f"{f', 错误={num_errors}' if num_errors else ''}")
        print(f"  准确率: {accuracy:.4f}")
        print(f"  AUC: {auc if auc is not None else f'未计算（{auc_note}）'}")
        print(f"  fake: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
              f"| FPR={m['fpr']:.4f}")
        print(f"  混淆矩阵: TP={tp} FN={fn} FP={fp} TN={tn}")
        print(f"  日志目录: {self.run_dir}")
        print(f"{'='*60}")
