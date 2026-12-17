"""统一推理入口：生产端点和 benchmark runner 共用。

设计原则：
  - predict(wav, adapter) 不接收、不知道、不关心标签
  - 标签是 benchmark runner 从 manifest 读完后事后拼接的
  - 生产端点直接拿 InferenceResult 返回给调用方
  - 阈值判断用 adapter.threshold（各模型自己定，不统一 0.5）
"""
from dataclasses import dataclass

import numpy as np

from adapters.base import ModelAdapter


@dataclass
class InferenceResult:
    """统一推理结果。生产直接返回给调用方，benchmark 写入日志。"""
    raw_score: float       # 模型原始分数（wav2vec2=fake列softmax，ishiki=单logit）
    fake_prob: float       # 归一化概率（ishiki 直接等于 raw_score）
    is_fake: bool          # raw_score >= adapter.threshold 判为合成
    model: str             # 当前用的哪个模型
    threshold: float       # 当前用的阈值


def predict(wav: np.ndarray, adapter: ModelAdapter) -> InferenceResult:
    """统一推理入口。生产和 benchmark 都调这个。

    Args:
        wav: 16kHz 单声道 float32 波形，长度任意（适配器内部决定如何处理）
        adapter: 模型适配器（Wav2Vec2BaseAdapter / IshikiDeepfakeAdapter）

    Returns:
        InferenceResult(raw_score, fake_prob, is_fake, model_name, threshold)
    """
    raw_score, fake_prob = adapter.predict(wav)
    is_fake = raw_score >= adapter.threshold
    return InferenceResult(
        raw_score=round(raw_score, 6),
        fake_prob=round(fake_prob, 6),
        is_fake=is_fake,
        model=adapter.name,
        threshold=adapter.threshold,
    )
