"""ModelAdapter 抽象基类：定义统一契约。

统一契约（上游永远只看到这个）：
    输入:  np.ndarray, shape=(64600,), float32, 16kHz 单声道   ← load_wav 已做好
    输出:  float, fake_prob ∈ [0, 1]，越高越像 TTS 合成

每个适配器内部各管各的脏活：
    load()               # 各自的加载方式（HF from_pretrained vs ishiki create_predictor）
    infer_raw(wav)        # 各自的 forward，产出"原始分"（logit 或 2列logits）
    to_fake_prob(raw)     # 极性归一化：各自映射到统一的 fake_prob
"""
from abc import ABC, abstractmethod

import numpy as np

SR = 16000          # 统一采样率
WIN = 64600         # 4 秒窗 = 16000 * 4 + 600（wav2vec2 特征提取整除）


class ModelAdapter(ABC):
    """所有模型适配器的基类。子类必须实现 load / infer_raw / to_fake_prob。"""

    #: 模型名（日志和 config 用）
    name: str = "base"

    @abstractmethod
    def load(self) -> None:
        """加载模型权重到设备。启动时调用一次。"""
        ...

    @abstractmethod
    def infer_raw(self, wav: np.ndarray) -> np.ndarray | float:
        """原始前向，产出未归一化的原始分（logit 或 2列logits）。仅适配器内部使用。"""
        ...

    @abstractmethod
    def to_fake_prob(self, raw: np.ndarray | float) -> float:
        """极性归一化：raw → fake_prob ∈ [0,1]。极性反了就在这里翻转，永远不泄到上游。"""
        ...

    def predict(self, wav: np.ndarray) -> float:
        """统一入口：上游只调这个。输入 (WIN,) float32，返回 fake_prob。"""
        wav = self._validate(wav)
        raw = self.infer_raw(wav)
        return self.to_fake_prob(raw)

    @staticmethod
    def _validate(wav: np.ndarray) -> np.ndarray:
        """校验输入形状/类型，不匹配直接报错（不静默通过）。"""
        if wav.dtype != np.float32:
            raise TypeError(f"wav 必须是 float32，当前 {wav.dtype}")
        if wav.ndim != 1:
            raise ValueError(f"wav 必须是一维 (N,)，当前 shape={wav.shape}")
        if len(wav) != WIN:
            # 允许非 WIN 长度的输入，但要先裁剪/补零
            if len(wav) > WIN:
                return wav[:WIN]
            y = np.zeros(WIN, dtype=np.float32)
            y[: len(wav)] = wav
            return y
        return wav
