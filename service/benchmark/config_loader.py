"""benchmark 配置加载：从 yaml 读取实验参数，CLI 可选覆盖。

用法：
    cfg = load_config("configs/benchmark_config_finetuned.yaml")
    cfg = load_config("configs/benchmark_config_finetuned.yaml", cli_overrides={"window_sec": 2.0})
"""
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "benchmark_config_finetuned.yaml"

_VALID_MODELS = ("wav2vec2", "ishiki")
_VALID_CATEGORIES = ("fake", "real", "mix")


@dataclass
class BenchmarkConfig:
    """一次 benchmark 运行的全部参数（解析后）。"""
    model: str
    model_dir: str | None     # 模型目录；None = 用适配器内置默认
    window_sec: float | None    # manifest 模式必填；windows 模式由 jsonl 派生
    limit: int | None
    category: str
    warmup: int
    notes: str
    # 模式 1: 原始 manifest（fake/real 分文件）
    manifest_fake: Path | None
    manifest_real: Path | None
    wav_dir_fake: Path | None
    wav_dir_real: Path | None
    # 模式 2: 06 windows jsonl（单文件，含 start/end）
    windows_jsonl: Path | None
    data_root: Path | None
    # 通用
    logs_root: Path
    project_root: Path
    mode: str = "manifest"   # "manifest" / "windows"

    def __post_init__(self):
        # ---- 严格校验：参数不匹配直接报错，禁止静默通过 ----
        if self.model not in _VALID_MODELS:
            raise ValueError(f"未知 model: {self.model}，可选: {_VALID_MODELS}")
        if self.model_dir is not None and not Path(self.model_dir).is_dir():
            raise FileNotFoundError(f"model_dir 不存在或不是目录: {self.model_dir}")
        if self.category not in _VALID_CATEGORIES:
            raise ValueError(f"未知 category: {self.category}，可选: {_VALID_CATEGORIES}")
        if self.window_sec is not None and self.window_sec <= 0:
            raise ValueError(f"window_sec 必须 > 0，当前: {self.window_sec}")
        if self.limit is not None and self.limit <= 0:
            raise ValueError(f"limit 必须为正整数或 null，当前: {self.limit}")
        if self.warmup < 0:
            raise ValueError(f"warmup 必须 >= 0，当前: {self.warmup}")

        # ---- 模式判定与路径校验 ----
        if self.windows_jsonl:
            self.mode = "windows"
            self.windows_jsonl = Path(self.windows_jsonl)
            self.data_root = Path(self.data_root)
            if not self.windows_jsonl.exists():
                raise FileNotFoundError(f"windows_jsonl 不存在: {self.windows_jsonl}")
            if not self.data_root.exists():
                raise FileNotFoundError(f"data_root 不存在: {self.data_root}")
        else:
            self.mode = "manifest"
            if not self.manifest_fake or not self.manifest_real:
                raise ValueError("manifest 模式必须提供 manifest_fake 和 manifest_real")
            # 方案 A：manifest 模式必须提供 window_sec（从 start_sec 起读多久）
            if self.window_sec is None:
                raise ValueError("manifest 模式必须提供 window_sec（从 start_sec 起读多久）")
            self.manifest_fake = Path(self.manifest_fake)
            self.manifest_real = Path(self.manifest_real)
            self.wav_dir_fake = Path(self.wav_dir_fake)
            self.wav_dir_real = Path(self.wav_dir_real)
            # ---- 路径存在性校验（不静默通过） ----
            if self.category in ("fake", "mix"):
                if not self.manifest_fake.exists():
                    raise FileNotFoundError(f"manifest_fake 不存在: {self.manifest_fake}")
                if not self.wav_dir_fake.exists():
                    raise FileNotFoundError(f"wav_dir_fake 不存在: {self.wav_dir_fake}")
            if self.category in ("real", "mix"):
                if not self.manifest_real.exists():
                    raise FileNotFoundError(f"manifest_real 不存在: {self.manifest_real}")
                if not self.wav_dir_real.exists():
                    raise FileNotFoundError(f"wav_dir_real 不存在: {self.wav_dir_real}")

        self.logs_root = Path(self.logs_root)
        self.project_root = Path(self.project_root)


def load_config(
    config_path: str | Path | None = None,
    cli_overrides: dict | None = None,
) -> BenchmarkConfig:
    """读 yaml 并解析成 BenchmarkConfig。

    Args:
        config_path: yaml 路径；None = 用默认 configs/benchmark_config_finetuned.yaml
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
            # 模型目录：yaml 里写 model_dir 决定实际加载哪份权重；不写则用适配器默认
            model_dir=raw.get("model_dir"),
            # window_sec 不再给默认值；manifest 模式必须显式提供，windows 模式可 None
            window_sec=raw.get("window_sec"),
            limit=raw.get("limit"),
            category=raw.get("category", "mix"),
            warmup=raw.get("warmup", 3),
            notes=raw.get("notes", ""),
            # manifest 模式字段（可选）
            manifest_fake=raw.get("manifest_fake"),
            manifest_real=raw.get("manifest_real"),
            wav_dir_fake=raw.get("wav_dir_fake"),
            wav_dir_real=raw.get("wav_dir_real"),
            # windows 模式字段（可选）
            windows_jsonl=raw.get("windows_jsonl"),
            data_root=raw.get("data_root"),
            logs_root=raw.get("logs_root",
                              "/home/zimeng/work/projects/TTS/logs/benchmark"),
            project_root=raw.get("project_root",
                                 "/home/zimeng/work/projects/TTS"),
        )
    except KeyError as e:
        raise KeyError(f"配置文件 {config_path} 缺少必填字段: {e}") from e
