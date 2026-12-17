"""ModelAdapter 抽象基类：定义统一契约。

统一契约（上游永远只看到这个）：
    输入:  np.ndarray, shape=(N,), float32, 16kHz 单声道   ← load_wav 已做好
    输出:  float, fake_prob ∈ [0, 1]，越高越像 TTS 合成

每个适配器内部各管各的脏活：
    load()               # 各自的加载方式（HF from_pretrained vs ishiki create_predictor）
    infer_raw(wav)        # 各自的 forward，产出"原始分"（logit 或 2列logits）
    to_fake_prob(raw)     # 极性归一化：各自映射到统一的 fake_prob

注意：WIN 不再是全局固定值。wav2vec2 官方用 1 秒窗（16000），
      ishiki 内部自动处理任意长度。各适配器自己定输入长度。
"""
from abc import ABC, abstractmethod

import numpy as np

SR = 16000          # 统一采样率


class ModelAdapter(ABC):
    """所有模型适配器的基类。子类必须实现 load / infer_raw / to_fake_prob。"""

    #: 模型名（日志和 config 用）
    name: str = "base"

    #: 判定阈值。wav2vec2 用 softmax prob（默认0.5），ishiki 用原始 logit（需实测校准）
    threshold: float = 0.5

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

    def decision_score(self, raw_score: float, fake_prob: float) -> float:
        """Return the score compared with ``threshold`` for the final decision.

        By default, adapters whose threshold is calibrated in native-score space
        use ``raw_score``. Adapters with a probability threshold can override this.
        """
        return raw_score

    def predict(self, wav: np.ndarray) -> tuple[float, float]:
        """统一入口：上游只调这个。

        Returns:
            (raw_score, fake_prob)
            raw_score: 原始输出压成的标量（ishiki=单 logit；wav2vec2 已 override 为 fake 列 logit）
            fake_prob: 适配器计算的 fake 分数；是否校准为概率取决于模型实现
        """
        wav = self._validate(wav)
        raw = self.infer_raw(wav)
        prob = self.to_fake_prob(raw)
        # 把 raw 压成 float 方便存日志
        if isinstance(raw, np.ndarray):
            raw_float = float(raw[0]) if raw.size == 1 else float(raw.mean())
        else:
            raw_float = float(raw)
        return raw_float, prob

    @staticmethod
    def _validate(wav: np.ndarray) -> np.ndarray:
        """校验输入形状/类型，不匹配直接报错（不静默通过）。

        不做强制裁剪/补零——长度由调用方（benchmark runner）决定，
        各适配器内部决定如何处理不同长度。
        """
        if wav.dtype != np.float32:
            raise TypeError(f"wav 必须是 float32，当前 {wav.dtype}")
        if wav.ndim != 1:
            raise ValueError(f"wav 必须是一维 (N,)，当前 shape={wav.shape}")
        return wav
