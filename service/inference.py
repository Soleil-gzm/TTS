"""统一推理入口：生产端点和 benchmark runner 共用。

设计原则：
  - predict(wav, adapter) 不接收、不知道、不关心标签
  - 标签是 benchmark runner 从 manifest 读完后事后拼接的
  - 生产端点直接拿 InferenceResult 返回给调用方
"""
from dataclasses import dataclass

import numpy as np

from adapters.base import ModelAdapter


@dataclass
class InferenceResult:
    """统一推理结果。生产直接返回给调用方，benchmark 写入日志。"""
    fake_prob: float       # 0~1，越高越像 TTS 合成
    is_fake: bool          # fake_prob >= threshold 判为合成
    model: str             # 当前用的哪个模型


def predict(wav: np.ndarray, adapter: ModelAdapter,
            threshold: float = 0.5) -> InferenceResult:
    """统一推理入口。生产和 benchmark 都调这个。

    Args:
        wav: 16kHz 单声道 float32 波形，长度任意（适配器内部决定如何处理）
        adapter: 模型适配器（Wav2Vec2BaseAdapter / IshikiDeepfakeAdapter）
        threshold: fake 判定阈值，默认 0.5

    Returns:
        InferenceResult(fake_prob, is_fake, model_name)
    """
    fake_prob = adapter.predict(wav)
    return InferenceResult(
        fake_prob=round(fake_prob, 4),
        is_fake=fake_prob >= threshold,
        model=adapter.name,
    )
