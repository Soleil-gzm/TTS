"""benchmark 数据加载：读 manifest，生成样本列表。

每条样本对应 manifest 里的一行：
  - wav_path  = dataset/data_left_no_ring/{category}/{file_name}
  - start_sec = segments[0].start_sec （第一个语音段的起始时间）
  - gt_label  = category（fake / real）
  - duration_sec = 文件总时长（用于边界检查）
"""
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

DATASET_ROOT = Path("/home/zimeng/work/projects/TTS/dataset/data_left_no_ring")


@dataclass
class BenchmarkSample:
    """一条 benchmark 样本。"""
    file_name: str
    category: str          # "fake" / "real"（真值标签）
    start_sec: float      # 第一个语音段的起始时间
    duration_sec: float    # 文件总时长
    wav_path: Path = field(init=False)

    def __post_init__(self):
        self.wav_path = DATASET_ROOT / self.category / self.file_name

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


def load_manifest(manifest_path: str | Path) -> list[BenchmarkSample]:
    """读一个 manifest jsonl 文件，返回样本列表。"""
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
            ))
    return samples


def load_all_samples(
    fake_manifest: str | Path | None = None,
    real_manifest: str | Path | None = None,
    category: str = "both",
    limit: int | None = None,
    shuffle: bool = False,
    seed: int = 42,
) -> list[BenchmarkSample]:
    """加载 fake + real 两个 manifest，合成样本列表。

    Args:
        fake_manifest: fake manifest 路径，默认 dataset 下的标准路径
        real_manifest: real manifest 路径
        category: "fake" / "real" / "both"
        limit: 每个类别最多取多少条（None = 全部）
        shuffle: 是否随机打乱（默认按 manifest 顺序）
        seed: 随机种子，保证可复现

    Returns:
        混合后的样本列表
    """
    fake_manifest = fake_manifest or DATASET_ROOT / "manifest_fake_webrtcvad.jsonl"
    real_manifest = real_manifest or DATASET_ROOT / "manifest_real_webrtcvad.jsonl"

    samples = []
    if category in ("fake", "both"):
        fake_samples = load_manifest(fake_manifest)
        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(fake_samples)
        if limit:
            fake_samples = fake_samples[:limit]
        samples.extend(fake_samples)
    if category in ("real", "both"):
        real_samples = load_manifest(real_manifest)
        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(real_samples)
        if limit:
            real_samples = real_samples[:limit]
        samples.extend(real_samples)

    return samples
