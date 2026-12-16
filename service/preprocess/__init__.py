"""数据预处理：双声道选道 + VAD 找有效段 + 截 4 秒窗。

服务上线时直接传入有效段，不做这里；
本模块用于离线数据集制作（设计文档任务4：测试/训练数据自己处理）。
"""
from .audio_preprocess import preprocess_wav, PreprocessResult

__all__ = ["preprocess_wav", "PreprocessResult"]
