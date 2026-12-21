"""benchmark 数据加载：读 manifest，生成样本列表。

每条样本对应 manifest 里的一行：
  - wav_path  = <wav_dir>/<file_name>（wav_dir 由配置传入，不做拼接）
  - start_sec = segments[0].start_sec （第一个语音段的起始时间）
  - gt_label  = category（fake / real）
  - duration_sec = 文件总时长（用于边界检查）
"""
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class BenchmarkSample:
    """一条 benchmark 样本。"""
    file_name: str
    category: str          # "fake" / "real"（真值标签）
    start_sec: float      # 第一个语音段的起始时间
    duration_sec: float    # 文件总时长
    wav_dir: Path = field(default=None)
    wav_path: Path = field(init=False)

    def __post_init__(self):
        self.wav_path = self.wav_dir / self.file_name

    def validate(self, window_sec: float) -> str | None:
        """返回 warning 字符串，或 None 表示无异常。

        错误（直接 raise）：
          - start_sec 超出文件时长（数据异常，不静默通过）

        Warning（记录但不中断）：
          - start_sec + window_sec 超出文件时长（通话被截断的真实场景）
        """
        if self.start_sec > self.duration_sec:
            raise ValueError(
                f"start_sec={self.start_sec} 超出文件时长 "
                f"{self.duration_sec:.2f}s: {self.file_name}"
            )
        if self.start_sec + window_sec > self.duration_sec:
            actual = self.duration_sec - self.start_sec
            return (
                f"窗口截断：请求 {window_sec}s，实际只能取 {actual:.2f}s "
                f"(start={self.start_sec}s, duration={self.duration_sec:.2f}s)"
            )
        return None


def load_manifest(
    manifest_path: str | Path,
    wav_dir: str | Path,
) -> list[BenchmarkSample]:
    """读一个 manifest jsonl 文件，返回样本列表。

    Args:
        manifest_path: manifest jsonl 文件路径
        wav_dir: 该 manifest 对应的 wav 文件目录（完整路径，不做拼接）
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
                # 没有语音段的文件直接跳过（无意义样本）
                continue
            samples.append(BenchmarkSample(
                file_name=entry["file_name"],
                category=entry["category"],
                start_sec=segments[0]["start_sec"],
                duration_sec=entry["duration_sec"],
                wav_dir=wav_dir,
            ))
    return samples


def load_all_samples(
    fake_manifest: str | Path | None = None,
    real_manifest: str | Path | None = None,
    category: str = "mix",
    limit: int | None = None,
    wav_dir_fake: str | Path | None = None,
    wav_dir_real: str | Path | None = None,
) -> list[BenchmarkSample]:
    """加载 fake + real 两个 manifest，合成样本列表。

    取数规则：按 manifest 顺序从头取，不随机。

    Args:
        fake_manifest: fake manifest 路径
        real_manifest: real manifest 路径
        category: "fake" / "real" / "mix"
            - "fake":  只取 fake，limit 条
            - "real":  只取 real，limit 条
            - "mix":   fake 取 limit 条 + real 取 limit 条 = 2*limit 条
        limit: 每个类别最多取多少条（None = 全部）
        wav_dir_fake: fake 类 wav 文件目录（完整路径）
        wav_dir_real: real 类 wav 文件目录（完整路径）

    Returns:
        混合后的样本列表
    """
    samples = []
    if category in ("fake", "mix"):
        fake_samples = load_manifest(fake_manifest, wav_dir=wav_dir_fake)
        if limit:
            fake_samples = fake_samples[:limit]
        samples.extend(fake_samples)
    if category in ("real", "mix"):
        real_samples = load_manifest(real_manifest, wav_dir=wav_dir_real)
        if limit:
            real_samples = real_samples[:limit]
        samples.extend(real_samples)

    return samples


# ---------------- 06 windows jsonl 模式 ----------------
# 06_sliding_window.py 产出的格式:
#   {"file_name": "x.wav", "src_rel_path": "test/fake/x.wav",
#    "category": "fake", "cluster_tag": "fake_c0",
#    "start_sec": 0.0, "end_sec": 1.0, "speech_ratio": 0.74}


def load_window_manifest(
    windows_jsonl: str | Path,
    data_root: str | Path,
    category: str = "mix",
    limit: int | None = None,
) -> list[BenchmarkSample]:
    """读 06 产出的 windows jsonl，每条窗 = 一个 BenchmarkSample。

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
            # start_sec 直接从 jsonl 读，不再用 segments[0]
            # duration_sec 用 end_sec（窗长 = 1s）
            wav_path = data_root / entry["src_rel_path"]
            samples.append(BenchmarkSample(
                file_name=entry["file_name"],
                category=cat,
                start_sec=entry["start_sec"],
                duration_sec=entry["end_sec"],  # 窗的时长（1s），用于 validate
                wav_dir=wav_path.parent,         # wav_path 已完整指向 hardlink
            ))
    if limit:
        samples = samples[:limit]
    return samples
