"""统一推理入口：生产端点和 benchmark runner 共用。

设计原则：
  - predict(wav, adapter) 不接收、不知道、不关心标签
  - 标签是 benchmark runner 从 manifest 读完后事后拼接的
  - 生产端点直接拿 InferenceResult 返回给调用方
  - 判决阈值来自 adapter.threshold（由 service_config.yaml 注入）
  - 三层判决：tts / real / suspect（中间地带转人工）
"""
from dataclasses import dataclass

import numpy as np

from adapters.base import ModelAdapter


@dataclass
class InferenceResult:
    """统一推理结果。生产直接返回给调用方，benchmark 写入日志。"""
    raw_score: float       # 模型原始分数（wav2vec2=fake列softmax，ishiki=单logit）
    fake_prob: float       # 归一化概率（ishiki 直接等于 raw_score）
    is_fake: bool         # verdict == "tts"
    verdict: str          # "tts" / "real" / "suspect"（三层判决）
    model: str            # 当前用的哪个模型
    threshold: float      # 当前用的主阈值


def predict(
    wav: np.ndarray,
    adapter: ModelAdapter,
    suspect_range: tuple[float, float] = (0.5, 0.99),
) -> InferenceResult:
    """统一推理入口。生产和 benchmark 都调这个。

    Args:
        wav: 16kHz 单声道 float32 波形，长度任意（适配器内部决定如何处理）
        adapter: 模型适配器（Wav2Vec2BaseAdapter / IshikiDeepfakeAdapter）
        suspect_range: (lower, upper) 存疑区边界。
            fake_prob >= upper           → verdict="tts",  is_fake=True
            fake_prob <= lower          → verdict="real", is_fake=False
            lower < fake_prob < upper   → verdict="suspect", is_fake=False

    Returns:
        InferenceResult(raw_score, fake_prob, is_fake, verdict, model_name, threshold)
    """
    raw_score, fake_prob = adapter.predict(wav)

    lo, hi = suspect_range
    if fake_prob >= hi:
        verdict, is_fake = "tts", True
    elif fake_prob <= lo:
        verdict, is_fake = "real", False
    else:
        verdict, is_fake = "suspect", False

    return InferenceResult(
        raw_score=round(raw_score, 6),
        fake_prob=round(fake_prob, 6),
        is_fake=is_fake,
        verdict=verdict,
        model=adapter.name,
        threshold=adapter.threshold,
    )
