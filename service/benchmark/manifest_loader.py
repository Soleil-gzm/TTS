"""benchmark 数据加载：读 manifest / windows jsonl，生成样本列表。

每条样本对应一行：
  - wav_path   = 完整 wav 文件路径
  - start_sec  = 语音段/窗的起始时间
  - gt_label   = category（fake / real）
  - window_len = 窗长（manifest 模式由 cfg.window_sec 决定；windows 模式由
                 jsonl 的 end_sec - start_sec 派生——方案 A）
  - duration_sec = 文件总时长（用于边界检查；windows 模式若 06 未写入则为 None，
                 此时跳过截断检查，因为 06 已保证窗合法）
"""
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class BenchmarkSample:
    """一条 benchmark 样本。

    window_len 语义：
      - manifest 模式：由 cfg.window_sec 指定（从 start_sec 起读多久）
      - windows 模式：由 jsonl 的 end_sec - start_sec 派生（方案 A：窗长由 06 决定）

    duration_sec 语义（统一为"文件总时长"）：
      - manifest 模式：从 manifest 的 duration_sec 读
      - windows 模式：从 jsonl 的 duration_sec 读（06 若未提供则为 None，
        此时跳过"截断检查"，因为 06 已保证窗合法）
    """
    file_name: str
    category: str          # "fake" / "real"（真值标签）
    start_sec: float       # 窗/语音段的起始时间
    duration_sec: float | None  # 文件总时长（None = 未知，跳过截断检查）
    window_len: float      # 窗长（读取多少秒）
    wav_path: Path         # 完整 wav 文件路径
    mode: str = "manifest"  # "manifest" / "windows"

    def validate(self) -> str | None:
        """返回 warning 字符串，或 None 表示无异常。

        错误（直接 raise）：
          - start_sec < 0（数据异常）
          - window_len <= 0（数据异常）
          - start_sec 超出文件时长（数据异常，不静默通过）

        Warning（记录但不中断）：
          - start_sec + window_len 超出文件时长（通话被截断的真实场景）
          - duration_sec 为 None 时跳过截断检查
        """
        if self.start_sec < 0:
            raise ValueError(f"start_sec={self.start_sec} < 0: {self.file_name}")
        if self.window_len <= 0:
            raise ValueError(f"window_len={self.window_len} <= 0: {self.file_name}")
        if self.duration_sec is None:
            return None  # 文件时长未知（windows 模式 06 未写），跳过截断检查
        if self.start_sec > self.duration_sec:
            raise ValueError(
                f"start_sec={self.start_sec} 超出文件时长 "
                f"{self.duration_sec:.2f}s: {self.file_name}"
            )
        if self.start_sec + self.window_len > self.duration_sec:
            actual = self.duration_sec - self.start_sec
            return (
                f"窗口截断：请求 {self.window_len}s，实际只能取 {actual:.2f}s "
                f"(start={self.start_sec}s, duration={self.duration_sec:.2f}s)"
            )
        return None


def load_manifest(
    manifest_path: str | Path,
    wav_dir: str | Path,
    window_sec: float,
) -> list[BenchmarkSample]:
    """读一个 manifest jsonl 文件，返回样本列表。

    Args:
        manifest_path: manifest jsonl 文件路径
        wav_dir: 该 manifest 对应的 wav 文件目录（完整路径）
        window_sec: 从 start_sec 起读取的窗长
    """
    wav_dir = Path(wav_dir)
    samples = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            segments = entry.get("segments", [])
            if not segments:
                continue
            samples.append(BenchmarkSample(
                file_name=entry["file_name"],
                category=entry["category"],
                start_sec=segments[0]["start_sec"],
                duration_sec=entry["duration_sec"],
                window_len=window_sec,
                wav_path=wav_dir / entry["file_name"],
                mode="manifest",
            ))
    return samples


def load_all_samples(
    fake_manifest: str | Path | None = None,
    real_manifest: str | Path | None = None,
    category: str = "mix",
    limit: int | None = None,
    wav_dir_fake: str | Path | None = None,
    wav_dir_real: str | Path | None = None,
    window_sec: float = 4.0,
) -> list[BenchmarkSample]:
    """加载 fake + real 两个 manifest，合成样本列表。

    取数规则：按 manifest 顺序从头取，不随机。
    """
    samples = []
    if category in ("fake", "mix"):
        fake_samples = load_manifest(fake_manifest, wav_dir=wav_dir_fake,
                                     window_sec=window_sec)
        if limit is not None:
            fake_samples = fake_samples[:limit]
        samples.extend(fake_samples)
    if category in ("real", "mix"):
        real_samples = load_manifest(real_manifest, wav_dir=wav_dir_real,
                                     window_sec=window_sec)
        if limit is not None:
            real_samples = real_samples[:limit]
        samples.extend(real_samples)

    return samples


# ---------------- 06 windows jsonl 模式 ----------------
# 06_sliding_window.py 产出的格式:
#   {"file_name": "x.wav", "src_rel_path": "test/fake/x.wav",
#    "category": "fake", "cluster_tag": "fake_c0",
#    "start_sec": 0.0, "end_sec": 1.0, "speech_ratio": 0.74,
#    "duration_sec": 5.20}  (可选，06 新版本才写)


def load_window_manifest(
    windows_jsonl: str | Path,
    data_root: str | Path,
    category: str = "mix",
    limit: int | None = None,
) -> list[BenchmarkSample]:
    """读 06 产出的 windows jsonl，每条窗 = 一个 BenchmarkSample。

    方案 A：窗长由 jsonl 的 end_sec - start_sec 派生，不接受外部 window_sec。

    Args:
        windows_jsonl: 06 的 windows jsonl 路径（如 test_windows.jsonl）
        data_root: data_cluster_set 根目录（wav hardlink 所在处）
        category: "fake" / "real" / "mix"，过滤类别
        limit: 最多取多少条窗（None = 全部）

    Returns:
        BenchmarkSample 列表，wav_path = data_root / src_rel_path
    """
    data_root = Path(data_root)
    samples = []
    with open(windows_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            cat = entry.get("category")
            if category != "mix" and cat != category:
                continue
            win_len = float(entry["end_sec"]) - float(entry["start_sec"])
            samples.append(BenchmarkSample(
                file_name=entry["file_name"],
                category=cat,
                start_sec=float(entry["start_sec"]),
                # 06 若在新版本里写了 duration_sec 就用它；没有就 None（跳过截断检查）
                duration_sec=entry.get("duration_sec"),
                window_len=win_len,
                # 直接传完整路径，不再走 wav_dir / file_name 二次拼接
                wav_path=data_root / entry["src_rel_path"],
                mode="windows",
            ))
    if limit is not None:
        samples = samples[:limit]
    return samples
