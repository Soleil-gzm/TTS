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
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        win_str = f"{window_sec:.1f}".replace(".", "_")
        self.run_id = f"{ts}_{model_name}_win{win_str}"
        self.run_dir = logs_root / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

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

        self.run_meta["num_samples"] = num_samples
        self.run_meta["fake_count"] = fake_count
        self.run_meta["real_count"] = real_count

        # ---- 计算聚合统计 ----
        def _stats(key: str) -> dict:
            vals = [s[key] for s in samples if s.get(key) is not None]
            if not vals:
                return {"mean": 0, "median": 0, "p95": 0, "max": 0}
            arr = np.array(vals)
            return {
                "mean": round(float(arr.mean()), 2),
                "median": round(float(np.median(arr)), 2),
                "p95": round(float(np.percentile(arr, 95)), 2),
                "max": round(float(arr.max()), 2),
            }

        correct = sum(1 for s in samples if s.get("correct"))
        accuracy = round(correct / num_samples, 4) if num_samples else 0

        # 混淆矩阵
        tp = sum(1 for s in samples if s["gt_label"] == "fake" and s["pred_label"] == "fake")
        fn = sum(1 for s in samples if s["gt_label"] == "fake" and s["pred_label"] == "real")
        fp = sum(1 for s in samples if s["gt_label"] == "real" and s["pred_label"] == "fake")
        tn = sum(1 for s in samples if s["gt_label"] == "real" and s["pred_label"] == "real")

        # 分标签准确率
        fake_correct = sum(1 for s in samples if s["gt_label"] == "fake" and s["correct"])
        real_correct = sum(1 for s in samples if s["gt_label"] == "real" and s["correct"])

        # raw_score 分布（按真值标签分组，用于校准阈值）
        fake_raw = [s["raw_score"] for s in samples if s["gt_label"] == "fake" and s.get("raw_score") is not None]
        real_raw = [s["raw_score"] for s in samples if s["gt_label"] == "real" and s.get("raw_score") is not None]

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
            "accuracy": accuracy,
            "confusion_matrix": {"TP": tp, "FN": fn, "FP": fp, "TN": tn},
            "phase_stats_ms": {
                "t_load": _stats("t_load_ms"),
                "t_preprocess": _stats("t_preprocess_ms"),
                "t_infer": _stats("t_infer_ms"),
                "t_total": _stats("t_total_ms"),
            },
            "per_label_accuracy": {
                "fake": round(fake_correct / fake_count, 4) if fake_count else 0,
                "real": round(real_correct / real_count, 4) if real_count else 0,
            },
            "raw_score_distribution": {
                "fake": _raw_stats(fake_raw),
                "real": _raw_stats(real_raw),
            },
        }

        # ---- 写文件 ----
        with open(self.run_dir / "run_meta.json", "w", encoding="utf-8") as f:
            json.dump(self.run_meta, f, ensure_ascii=False, indent=2)
        with open(self.run_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(f"\n{'='*60}")
        print(f"运行完成: {self.run_id}")
        print(f"  样本数: {num_samples} (fake={fake_count}, real={real_count})")
        print(f"  准确率: {accuracy:.4f}")
        print(f"  混淆矩阵: TP={tp} FN={fn} FP={fp} TN={tn}")
        print(f"  日志目录: {self.run_dir}")
        print(f"{'='*60}")
