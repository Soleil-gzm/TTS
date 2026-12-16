"""模型加载 + 推理：全局只加载一次，供 FastAPI 服务复用。

复用 model_benchmark.ipynb 里 hf-wav2vec2-base 的推理逻辑。
"""
from pathlib import Path
from math import gcd

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

# ---- 配置：换模型只改这两行 ----
MODEL_DIR = "/home/zimeng/work/projects/TTS/models/deepfake-audio-detector-wav2vec2"
SR, WIN = 16000, 64600          # 16kHz, 4秒窗
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def load_wav(p) -> np.ndarray:
    """读任意音频文件 -> 16k 单声道 float32, 裁/补到 WIN 长度。"""
    x, sr = sf.read(str(p), dtype="float32", always_2d=True)
    x = x.mean(axis=1)          # 沿声道维求平均，立体声变单声道 (N,)
    if sr != SR:
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)      # 重采样到SR 16000
    x = x - x.mean()
    if len(x) >= WIN:
        return x[:WIN]
    y = np.zeros(WIN, dtype=np.float32)
    y[:len(x)] = x
    return y


class Predictor:
    """封装模型加载和推理。启动时实例化一次，之后常驻内存。"""

    def __init__(self):
        print(f"加载模型: {MODEL_DIR}")
        self.processor = AutoFeatureExtractor.from_pretrained(MODEL_DIR)
        self.model = AutoModelForAudioClassification.from_pretrained(MODEL_DIR).to(DEVICE).eval()
        self.fake_idx = self._detect_fake_index()
        print(f"模型已加载 on {DEVICE} | fake 列索引={self.fake_idx}")

    def _detect_fake_index(self) -> int:
        """从 config 的 id2label 判断哪一列是 fake。"""
        id2label = self.model.config.id2label
        for idx, label in id2label.items():
            if "fake" in str(label).lower() or "spoof" in str(label).lower():
                return int(idx)
        return 0   # 默认第0列

    @torch.no_grad()
    def predict(self, wav: np.ndarray) -> float:
        """输入 (WIN,) 的 float32 波形，返回 fake_prob (0~1)。"""
        inputs = self.processor(wav, sampling_rate=SR, return_tensors="pt", padding=True)
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        logits = self.model(**inputs).logits
        prob = torch.softmax(logits, dim=-1)[0, self.fake_idx].item()
        return float(prob)


# 全局单例：模块 import 时就加载好，服务全程复用
predictor = Predictor()
