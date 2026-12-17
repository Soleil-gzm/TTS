"""wav2vec2-base 适配器：HF standard 路径。

模型: models/deepfake-audio-detector-wav2vec2
架构: wav2vec2 骨干（12层Transformer, 768维）+ 分类头
输出: 2 列 logits → softmax，id2label = {0: fake, 1: real}
极性: fake 列 = softmax(logits)[fake_idx]；若实测极性反了，在 to_fake_prob 里做 1 - prob

输入窗口：官方要求固定 1 秒（max_length=16000, truncation + zero padding）。
         训练时用 1 秒窗，推理时也必须喂 1 秒。
"""
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from .base import ModelAdapter, SR

MODEL_DIR = "/home/zimeng/work/projects/TTS/models/deepfake-audio-detector-wav2vec2"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
WIN_1SEC = 16000          # 官方固定 1 秒窗口


class Wav2Vec2BaseAdapter(ModelAdapter):
    """deepfake-audio-detector-wav2vec2 的适配器。"""

    name = "wav2vec2-base"
    threshold = 0.5          # softmax prob 在 [0,1]，用 0.5 分界

    def __init__(self, model_dir: str = MODEL_DIR, device: str = DEVICE):
        self.model_dir = model_dir
        self.device = device
        self.processor = None
        self.model = None
        self.fake_idx = 0          # config id2label: 0=fake, 1=real
        self.polarity_flip = False  # 冒烟测试若发现极性反，设 True

    def load(self) -> None:
        print(f"[wav2vec2-base] 加载模型: {self.model_dir}")
        self.processor = AutoFeatureExtractor.from_pretrained(self.model_dir)
        self.model = AutoModelForAudioClassification.from_pretrained(self.model_dir)
        self.model = self.model.to(self.device).eval()
        # 从 config 的 id2label 确认 fake 列索引
        id2label = self.model.config.id2label
        for idx, label in id2label.items():
            if "fake" in str(label).lower() or "spoof" in str(label).lower():
                self.fake_idx = int(idx)
                break
        print(f"[wav2vec2-base] 加载完成 on {self.device} | fake_idx={self.fake_idx} id2label={id2label}")

    @torch.no_grad()
    def infer_raw(self, wav: np.ndarray) -> np.ndarray:
        """返回 2 列 logits, shape=(2,)。

        官方要求固定 1 秒窗口（16000）：超出截断，不足补零。
        """
        # 裁/补到 1 秒（16000 点），与官方训练时一致
        if len(wav) > WIN_1SEC:
            wav = wav[:WIN_1SEC]
        elif len(wav) < WIN_1SEC:
            y = np.zeros(WIN_1SEC, dtype=np.float32)
            y[: len(wav)] = wav
            wav = y

        inputs = self.processor(wav, sampling_rate=SR, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        logits = self.model(**inputs).logits  # (1, 2)
        return logits[0].cpu().numpy()

    def to_fake_prob(self, raw: np.ndarray) -> float:
        """raw shape=(2,) → softmax[fake_idx] ∈ [0,1]。"""
        logits = torch.from_numpy(np.asarray(raw, dtype=np.float32))
        prob = torch.softmax(logits, dim=-1)[self.fake_idx].item()
        if self.polarity_flip:
            prob = 1.0 - prob
        return float(prob)
