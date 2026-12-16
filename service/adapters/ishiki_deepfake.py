"""ishiki-deepfake-0.5 适配器：私有 runtime 路径。

模型: models/ishiki-deepfake-0.5
架构: 自定义 14 子模型加权融合（WB宽带/PSTN电话网/ASV 场景自适应）
输出: 单 logit → sigmoid
极性: 已验证 TTS > REAL，fake_prob = sigmoid(logit)
"""
import sys
import types
from pathlib import Path

import numpy as np
import torch

from .base import ModelAdapter, WIN

ISHIKI_DIR = "/home/zimeng/work/projects/TTS/models/ishiki-deepfake-0.5"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def _ensure_stub_modules() -> None:
    """为 eval_full_dataset.py 顶层 import 的 edits/models 注入空 stub。

    这两个模块是评测（eval）用的，推理路径（create_predictor → forward_crop_batch）
    实际用不到，但 eval_full_dataset.py 在顶层 `import edits, models, scores as hs`，
    没有 stub 会直接 ModuleNotFoundError。注入空模块让 import 通过。
    """
    for name in ("edits", "models"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)


class IshikiDeepfakeAdapter(ModelAdapter):
    """ishiki-deepfake-0.5 的适配器。

    注意：inference.py 里 sys.path.insert 了 runtime/ 目录，import 顺序敏感。
    本适配器在 load() 时统一处理路径注入。
    """

    name = "ishiki-318M"

    def __init__(self, model_dir: str = ISHIKI_DIR, device: str = DEVICE, variant: str = "318M"):
        self.model_dir = model_dir
        self.device = device
        self.variant = variant
        self.predict_fn = None  # inference.create_predictor 返回的闭包
        self.polarity_flip = False  # 方向已验证：fake logit > real logit，不需翻转

    def load(self) -> None:
        print(f"[ishiki-318M] 加载模型: {self.model_dir} variant={self.variant}")
        # 注入模型根目录（能 import inference.py）和 runtime 目录
        # （inference.py 依赖 eval_full_dataset / eval_full_v10 / compressed_modules / ssl_model）
        for d in (str(self.model_dir), str(Path(self.model_dir) / "runtime")):
            if d not in sys.path:
                sys.path.insert(0, d)

        # 延迟 import：inference.py 模块 import 时会自己再做一次 sys.path.insert(0, runtime)
        # 且依赖 safetensors / fairseq 造假模块
        _ensure_stub_modules()
        from inference import create_predictor

        self.predict_fn = create_predictor(
            ckpt_dir_or_id=self.model_dir,
            device=self.device,
            batch_size=1,
            variant=self.variant,
        )
        print(f"[ishiki-318M] 加载完成 on {self.device}")

    @torch.no_grad()
    def infer_raw(self, wav: np.ndarray) -> float:
        """输入单条 (WIN,) → 返回单 logit（float）。

        create_predictor 的 predict 接受 batch（np.ndarray list 或 2D array），
        内部做 forward_crop_batch。这里包成 batch_size=1 调用。
        """
        # predict(wavs1) 接受 1D 或 2D np array，返回 shape=(N,) 的 float32 logits
        logit = self.predict_fn(wav[np.newaxis, :])  # (1,) ndarray
        return float(logit.reshape(-1)[0])

    def to_fake_prob(self, raw: float) -> float:
        """单 logit → fake_prob ∈ [0,1]。

        实测 logit 值域 1~19，sigmoid 全饱和到 ~1.0 丢失区分度。
        改用 tanh(raw / scale) 缩放到 [-1,1]，再映射到 [0,1]，保留中间区分度。
        scale=6 时 logit=0→0.5, logit=6→0.76, logit=12→0.96, logit=-6→0.24。
        """
        scale = 6.0
        p = 0.5 * (1.0 + float(torch.tanh(torch.tensor(raw / scale, dtype=torch.float32)).item()))
        if self.polarity_flip:
            p = 1.0 - p
        return p
