"""VAD（语音活动检测）：能量阈值版，找第一个语音段的起点。

设计文档任务4.3：
  - 简单版能量阈值（RMS 超倍数即有声）
  - 找到第一个语音段起点，从那里截 4 秒
  - 语音段 < 4 秒：补零，标记"短样本"

自适应阈值：不写死绝对值，按信号整体能量的比例来定。
"""
import numpy as np


def find_voice_start(
    x: np.ndarray,
    sr: int = 16000,
    frame_ms: float = 20.0,
    min_voiced_frames: int = 3,
    threshold_ratio: float = 0.1,
) -> int:
    """找第一个语音段的起点（样本点索引）。

    逻辑：
      1. 按 frame_ms 分帧，算每帧 RMS
      2. 阈值 = max(所有帧RMS) × threshold_ratio（自适应）
      3. 找第一个连续 min_voiced_frames 帧都超阈值的位置 = 语音起点

    参数:
        x: 单声道 float32 信号
        sr: 采样率
        frame_ms: 帧长（毫秒），默认 20ms
        min_voiced_frames: 连续超阈值帧数才认定为语音段（防抖）
        threshold_ratio: 阈值占最大帧RMS的比例（0.1 = 10%）

    返回:
        语音起点的样本点索引。如果整段都是静音，返回 0（兜底）。
    """
    frame_len = int(sr * frame_ms / 1000)
    n_frames = len(x) // frame_len
    if n_frames == 0:
        return 0

    # 算每帧 RMS
    rms_frames = np.array([
        float(np.sqrt((x[i * frame_len : (i + 1) * frame_len] ** 2).mean()))
        for i in range(n_frames)
    ])

    # 自适应阈值
    max_rms = float(rms_frames.max())
    if max_rms < 1e-6:
        return 0  # 全静音兜底
    threshold = max_rms * threshold_ratio

    # 找连续超阈值的起点
    voiced = rms_frames > threshold
    consecutive = 0
    start_frame = 0
    for i, v in enumerate(voiced):
        if v:
            consecutive += 1
            if consecutive >= min_voiced_frames:
                start_frame = i - min_voiced_frames + 1
                return start_frame * frame_len
        else:
            consecutive = 0

    return 0  # 没找到连续语音段，兜底从 0 开始
