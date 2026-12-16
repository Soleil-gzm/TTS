"""主入口：preprocess_wav() 串联全 pipeline。

原始通话 wav (8k, 立体声, 60s) → 有效 4 秒窗 (16k, 单声道, 64600)

pipeline:
  [1] 读 wav → 拆双声道
  [2] 选客户声道 (channel="right" 默认)
  [3] 重采样 → 16kHz
  [4] VAD 找第一个语音段起点
  [5] 从语音起点截 4 秒（64600 样本点），不足补零 + 标记 short_sample
  [6] 输出 (64600,) float32 + 元数据
"""
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .channel_select import select_channel
from .vad import find_voice_start

SR = 16000          # 统一输出采样率
WIN = 64600         # 4 秒窗 = 16000 * 4.04


@dataclass
class PreprocessResult:
    """预处理结果。wav 字段直接喂给模型适配器。"""
    wav: np.ndarray          # (64600,) float32, 16kHz 单声道
    vad_start: int           # VAD 找到的语音起点（样本点）
    duration: float          # 原始时长（秒）
    channel_used: int        # 用了哪个声道：0=左, 1=右
    short_sample: bool       # 语音段 < 4s 补零了
    rms_l: float             # 左声道全程 RMS（诊断用）
    rms_r: float             # 右声道全程 RMS


def preprocess_wav(path: str, channel: str = "right") -> PreprocessResult:
    """读原始通话 wav → 有效 4 秒窗。

    参数:
        path: wav 文件路径
        channel: "right"（右声道, index=1）/ "left" / "auto"
    """
    # [1] 读 wav
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    duration = len(x) / sr

    # [2] 选声道
    selected, ch_idx, rms_l, rms_r = select_channel(x, mode=channel)

    # [3] 重采样到 16kHz
    if sr != SR:
        g = gcd(int(sr), SR)
        selected = resample_poly(selected, SR // g, int(sr) // g).astype(np.float32)

    # 去均值（跟 predictor.load_wav 一致）
    selected = selected - selected.mean()

    # [4] VAD 找语音起点
    vad_start = find_voice_start(selected, sr=SR)

    # [5] 从语音起点截 4 秒
    end = vad_start + WIN
    if end >= len(selected):
        # 剩余不足 4 秒：截到末尾，后面补零
        segment = selected[vad_start:]
        short_sample = len(segment) < WIN
        y = np.zeros(WIN, dtype=np.float32)
        y[: len(segment)] = segment
    else:
        y = selected[vad_start:end]
        short_sample = False

    return PreprocessResult(
        wav=y,
        vad_start=vad_start,
        duration=round(duration, 2),
        channel_used=ch_idx,
        short_sample=short_sample,
        rms_l=round(rms_l, 6),
        rms_r=round(rms_r, 6),
    )
