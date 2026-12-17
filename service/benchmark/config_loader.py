"""benchmark 配置加载：从 yaml 读取实验参数，CLI 可选覆盖。

用法：
    cfg = load_config("configs/benchmark_config.yaml")
    cfg = load_config("configs/benchmark_config.yaml", cli_overrides={"window_sec": 2.0})
"""
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "benchmark_config.yaml"

_VALID_MODELS = ("wav2vec2", "ishiki")
_VALID_CATEGORIES = ("fake", "real", "mix")


@dataclass
class BenchmarkConfig:
    """一次 benchmark 运行的全部参数（解析后）。"""
    model: str
    window_sec: float
    limit: int | None
    category: str
    warmup: int
    notes: str
    dataset_root: Path
    manifest_fake: Path
    manifest_real: Path
    logs_root: Path
    project_root: Path

    def __post_init__(self):
        # ---- 严格校验：参数不匹配直接报错，禁止静默通过 ----
        if self.model not in _VALID_MODELS:
            raise ValueError(f"未知 model: {self.model}，可选: {_VALID_MODELS}")
        if self.category not in _VALID_CATEGORIES:
            raise ValueError(f"未知 category: {self.category}，可选: {_VALID_CATEGORIES}")
        if self.window_sec is not None and self.window_sec <= 0:
            raise ValueError(f"window_sec 必须 > 0，当前: {self.window_sec}")
        if self.limit is not None and self.limit <= 0:
            raise ValueError(f"limit 必须为正整数或 null，当前: {self.limit}")
        if self.warmup < 0:
            raise ValueError(f"warmup 必须 >= 0，当前: {self.warmup}")

        self.dataset_root = Path(self.dataset_root)
        self.project_root = Path(self.project_root)
        self.logs_root = Path(self.logs_root)
        # null / None -> 默认路径
        if self.manifest_fake is None:
            self.manifest_fake = self.dataset_root / "manifest_fake_webrtcvad.jsonl"
        else:
            self.manifest_fake = Path(self.manifest_fake)
        if self.manifest_real is None:
            self.manifest_real = self.dataset_root / "manifest_real_webrtcvad.jsonl"
        else:
            self.manifest_real = Path(self.manifest_real)


def load_config(
    config_path: str | Path | None = None,
    cli_overrides: dict | None = None,
) -> BenchmarkConfig:
    """读 yaml 并解析成 BenchmarkConfig。

    Args:
        config_path: yaml 路径；None = 用默认 configs/benchmark_config.yaml
        cli_overrides: CLI 覆盖的字段（key 与 yaml 字段同名，值优先于 yaml）
    """
    config_path = Path(config_path) if config_path else DEFAULT_CONFIG
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    # CLI 覆盖（仅非 None 的 key）
    overrides = {k: v for k, v in (cli_overrides or {}).items() if v is not None}
    raw.update(overrides)

    try:
        return BenchmarkConfig(
            model=raw["model"],
            window_sec=raw.get("window_sec", 4.0),
            limit=raw.get("limit"),
            category=raw.get("category", "mix"),
            warmup=raw.get("warmup", 3),
            notes=raw.get("notes", ""),
            dataset_root=raw.get("dataset_root",
                                 "/home/zimeng/work/projects/TTS/dataset/data_left_no_ring"),
            manifest_fake=raw.get("manifest_fake"),
            manifest_real=raw.get("manifest_real"),
            logs_root=raw.get("logs_root",
                              "/home/zimeng/work/projects/TTS/logs/benchmark"),
            project_root=raw.get("project_root",
                                 "/home/zimeng/work/projects/TTS"),
        )
    except KeyError as e:
        raise KeyError(f"配置文件 {config_path} 缺少必填字段: {e}") from e
