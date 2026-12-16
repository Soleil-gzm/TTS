"""模型适配器：统一接口，屏蔽两个候选模型的差异。

设计口径（见 note/1216-business-task-plan.md 任务1）：
  - 上游永远只看到统一契约：输入 (64600,) float32 16kHz 单声道 wav → 输出 fake_prob ∈ [0,1]
  - 极性归一化只在适配器内部做，raw 分绝不出适配器
  - 换模型 = 换适配器，服务代码零改动
"""
from .base import ModelAdapter
from .wav2vec2_base import Wav2Vec2BaseAdapter
from .ishiki_deepfake import IshikiDeepfakeAdapter

__all__ = ["ModelAdapter", "Wav2Vec2BaseAdapter", "IshikiDeepfakeAdapter"]
