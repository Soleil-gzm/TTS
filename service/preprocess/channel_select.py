"""双声道选道：从立体声 wav 里选出客户声道。

约定：
  "right" — 右声道（index=1），用户已确认这是需要的
  "left"  — 左声道（index=0）
  "auto"  — 按能量起伏判断：有说话有静音的是客户，持续稳态的是话务员/语音助手

输入是 soundfile 读出来的 (N, 2) float32 数组。
"""
import numpy as np


def select_channel(x: np.ndarray, mode: str = "right") -> tuple[np.ndarray, int, float, float]:
    """从立体声信号里选出一路。

    参数:
        x: shape=(N, 2) 的立体声信号
        mode: "right" / "left" / "auto"

    返回:
        (selected, channel_index, rms_l, rms_r)
        selected: 选中的单声道信号 (N,)
        channel_index: 0=左, 1=右
        rms_l / rms_r: 两个声道全程 RMS（诊断用）
    """
    if x.ndim == 1:
        # 已经是单声道
        return x, 0, 0.0, 0.0
    if x.ndim == 2 and x.shape[1] == 1:
        # always_2d=True 读出的单声道 (N,1)，压成 (N,)
        return x[:, 0], 0, 0.0, 0.0
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError(f"期望 shape=(N,2)/(N,1)/(N,)，实际 shape={x.shape}")

    ch_l = x[:, 0]
    ch_r = x[:, 1]
    rms_l = float(np.sqrt((ch_l ** 2).mean()))
    rms_r = float(np.sqrt((ch_r ** 2).mean()))

    if mode == "right":
        return ch_r, 1, rms_l, rms_r
    elif mode == "left":
        return ch_l, 0, rms_l, rms_r
    elif mode == "auto":
        # 能量起伏大的那个是客户：算短帧 RMS 的标准差，std 大的起伏大
        std_l = _frame_rms_std(ch_l)
        std_r = _frame_rms_std(ch_r)
        idx = 1 if std_r > std_l else 0
        selected = ch_r if idx == 1 else ch_l
        return selected, idx, rms_l, rms_r
    else:
        raise ValueError(f"未知 mode: {mode}，应为 right/left/auto")


def _frame_rms_std(x: np.ndarray, frame_ms: float = 30.0, sr: int = 16000) -> float:
    """算短帧 RMS 的标准差——起伏大说明有说话有静音，是客户声道。"""
    frame_len = int(sr * frame_ms / 1000)
    n_frames = len(x) // frame_len
    if n_frames == 0:
        return 0.0
    rms_vals = []
    for i in range(n_frames):
        seg = x[i * frame_len : (i + 1) * frame_len]
        rms_vals.append(float(np.sqrt((seg ** 2).mean())))
    return float(np.std(rms_vals))
