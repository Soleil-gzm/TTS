"""统一推理入口：生产端点和 benchmark runner 共用。

设计原则：
  - predict(wav, adapter) 不接收、不知道、不关心标签
  - 标签是 benchmark runner 从 manifest 读完后事后拼接的
  - 生产端点直接拿 InferenceResult 返回给调用方
  - 判决口径唯一：decision_score(raw, prob) >= adapter.threshold → 判为 fake

为什么单层 0.5（wav2vec2）而不是三层分层：
  旧版有 suspect_range=(0.5, 0.99) 中间地带，但在阈值校准阶段混入了
  "存疑区占比"等依赖分层假设的指标，导致 benchmark 与生产端口径错位。
  先以单层 0.5 跑 baseline；suspect 分层是后续可选增强，不进校准流程。
"""
from dataclasses import dataclass

from adapters.base import ModelAdapter


@dataclass
class InferenceResult:
    """统一推理结果。生产直接返回给调用方，benchmark 写入日志。"""
    raw_score: float       # 模型原始分数（wav2vec2=fake列logit，ishiki=单logit）
    fake_prob: float       # 归一化概率（wav2vec2=softmax[fake_idx]，ishiki 直接等于 logit）
    is_fake: bool         # decision_score >= threshold 判为合成
    model: str            # 当前用的哪个模型
    threshold: float      # 当前生效的判决阈值


def predict(
    wav,
    adapter: ModelAdapter,
) -> InferenceResult:
    """统一推理入口。生产和 benchmark 都调这个。

    判决逻辑（单一口径，不再有 suspect 分层）：
        score = adapter.decision_score(raw_score, fake_prob)
        is_fake = score >= adapter.threshold

    Args:
        wav: 16kHz 单声道 float32 波形
        adapter: 模型适配器（Wav2Vec2BaseAdapter / IshikiDeepfakeAdapter）

    Returns:
        InferenceResult(raw_score, fake_prob, is_fake, model_name, threshold)
    """
    raw_score, fake_prob = adapter.predict(wav)
    score = adapter.decision_score(raw_score, fake_prob)
    is_fake = bool(score >= adapter.threshold)

    return InferenceResult(
        raw_score=round(raw_score, 6),
        fake_prob=round(fake_prob, 6),
        is_fake=is_fake,
        model=adapter.name,
        threshold=adapter.threshold,
    )
