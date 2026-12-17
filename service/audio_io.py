"""音频加载与预处理：共享给生产端点和 benchmark runner。

拆分原则：
  - preprocess(raw, sr)  ：纯波形处理（立体声→单声道、重采样、DC去除），不裁长度
  - load_wav_from_file(p)：生产用，读完整文件 → preprocess
  - load_wav_segment(p, start_sec, window_sec)：benchmark 用，seek 到 start_sec 只读一段

长度策略：
  不做强制裁剪/补零到 WIN。喂多少就是多少，各适配器内部决定如何处理。
"""
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000  # 统一采样率


def preprocess(raw: np.ndarray, sr: int) -> np.ndarray:
    """共享前处理：立体声→单声道、重采样到16k、DC去除。

    不做长度裁剪/补零——长度由调用方决定。

    Args:
        raw: 原始波形，shape (N,) 或 (N, C)，dtype float32
        sr: 原始采样率

    Returns:
        (N,) float32, 16kHz 单声道
    """
    if raw.ndim > 1:
        raw = raw[:, 0]  # 取左声道（数据集为 data_left_no_ring，只取 left channel）
    if sr != SR:
        g = gcd(int(sr), SR)
        raw = resample_poly(raw, SR // g, int(sr) // g).astype(np.float32)
    raw = raw - raw.mean()  # DC 去除
    return raw.astype(np.float32)


def load_wav_from_file(p) -> np.ndarray:
    """生产用：读完整文件 → preprocess。

    对应 FastAPI 端点里 temp 文件的场景。
    """
    raw, sr = sf.read(str(p), dtype="float32", always_2d=True)
    return preprocess(raw, sr)


def load_wav_segment_raw(p, start_sec: float, window_sec: float) -> tuple[np.ndarray, int, float]:
    """benchmark 用：seek 到 start_sec，只读 window_sec 秒，**不做预处理**。

    对应上线时从通话某点取一段的场景。不读整段文件，节省 IO。
    预处理由调用方单独调用 preprocess()，方便分别计时。

    Args:
        p: wav 文件路径
        start_sec: 从第几秒开始读（来自 manifest 的 segments[0].start_sec）
        window_sec: 读多长

    Returns:
        (raw, sr, actual_window_sec)
        raw 是原始波形（可能多声道、未重采样），sr 是原始采样率
        actual_window_sec 可能 < window_sec（文件不够长时）

    Raises:
        ValueError: start_sec 超出文件时长（数据异常，不静默通过）
    """
    with sf.SoundFile(p) as f:
        total_sec = f.frames / f.samplerate
        if start_sec > total_sec:
            raise ValueError(
                f"start_sec={start_sec} 超出文件时长 {total_sec:.2f}s: {p}"
            )
        f.seek(int(start_sec * f.samplerate))
        remaining = f.frames - f.tell()        # 当前位置到文件尾还剩多少帧
        n_read = min(int(window_sec * f.samplerate), remaining)  # 取请求长度和剩余长度的较小值
        raw = f.read(n_read, dtype="float32", always_2d=True)    # 从当前位置读 n_read 帧
        sr = f.samplerate                       # 记录采样率

    actual_window_sec = n_read / sr
    return raw, sr, actual_window_sec
