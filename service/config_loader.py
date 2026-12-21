"""生产服务配置加载：从 yaml 读模型路径 + 判决阈值。

与 benchmark/config_loader.py 风格一致：dataclass + 严格校验，缺字段直接报错。

用法（main.py 启动时调一次）：
    from config_loader import load_service_config
    cfg = load_service_config()                    # 默认读 configs/service_config.yaml
    cfg = load_service_config("path/to/other.yaml")
"""
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "service_config.yaml"


@dataclass
class ServiceConfig:
    """生产服务的全部参数（解析后）。"""
    model_dir: str
    device: str
    threshold_primary: float     # decision_score >= 此值判 TTS（wav2vec2=prob 空间，ishiki=logit 空间）

    def __post_init__(self):
        # ---- 严格校验：参数不合法直接报错，禁止静默通过 ----
        if self.threshold_primary is None:
            raise ValueError("threshold_primary 不能为空")

        # ---- 路径存在性校验（启动时就发现问题，不等到请求才报）----
        if not Path(self.model_dir).exists():
            raise FileNotFoundError(f"model_dir 不存在: {self.model_dir}")


def load_service_config(config_path: str | Path | None = None) -> ServiceConfig:
    """读 yaml 并解析成 ServiceConfig。

    Args:
        config_path: yaml 路径；None = 用默认 configs/service_config.yaml
    """
    config_path = Path(config_path) if config_path else DEFAULT_CONFIG
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    try:
        return ServiceConfig(
            model_dir=raw["model"]["model_dir"],
            device=raw["model"].get("device", "cpu"),
            threshold_primary=raw["thresholds"]["primary"],
        )
    except KeyError as e:
        raise KeyError(f"配置文件 {config_path} 缺少必填字段: {e}") from e
