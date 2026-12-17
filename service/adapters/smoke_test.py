"""适配器冒烟测试：验证极性（TTS fake_prob > 真人 fake_prob）。

用法:
    cd /home/zimeng/work/projects/TTS/service
    python adapters/smoke_test.py            # 两个模型都测
    python adapters/smoke_test.py wav2vec2   # 只测 wav2vec2-base
    python adapters/smoke_test.py ishiki     # 只测 ishiki-318M

设计口径（note/1216-business-task-plan.md 1.3 节）：
    每个适配器 load 完自动跑 1 条 TTS + 1 条真人，断言 TTS 的 fake_prob > 真人的 fake_prob。
    断言失败立刻报错，防止极性反了上线。
"""
import sys
from pathlib import Path

import numpy as np

# 复用 service 目录下的 load_wav_from_file（自动处理重采样 + 取左声道 + DC去除）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audio_io import load_wav_from_file  # noqa: E402

FAKE_WAV = "/home/zimeng/work/projects/TTS/tasks/1214/val/processed/fake/fake_000.wav"
REAL_WAV = "/home/zimeng/work/projects/TTS/tasks/1214/val/processed/real/real_000.wav"


def smoke(adapter, label: str) -> None:
    """跑一条 fake + 一条 real，打印分数并断言极性。"""
    fake_wav = load_wav_from_file(FAKE_WAV)
    real_wav = load_wav_from_file(REAL_WAV)

    # 同时打印 raw 和归一化后的 prob，方便定位问题
    fake_raw = adapter.infer_raw(fake_wav)
    real_raw = adapter.infer_raw(real_wav)
    fake_prob = adapter.to_fake_prob(fake_raw)
    real_prob = adapter.to_fake_prob(real_raw)

    print(f"\n[{label}]")
    print(f"  fake: raw={fake_raw if np.isscalar(fake_raw) else np.round(fake_raw, 4)}  → fake_prob={fake_prob:.4f}")
    print(f"  real: raw={real_raw if np.isscalar(real_raw) else np.round(real_raw, 4)}  → fake_prob={real_prob:.4f}")
    print(f"  polarity_flip={adapter.polarity_flip}")

    if not (fake_prob > real_prob):
        raise AssertionError(
            f"[{label}] 极性异常！fake_prob({fake_prob:.4f}) <= real_prob({real_prob:.4f})。\n"
            f"  排查方向：\n"
            f"    1. 若 raw 方向确实反了（real_raw > fake_raw），在适配器里设 polarity_flip=True\n"
            f"    2. 若 raw 分布重叠（fake/real 无稳定方向），是模型/数据匹配问题，非适配器 bug"
        )
    print(f"  极性正常 ✓ (fake_prob > real_prob)")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"

    if which in ("all", "wav2vec2"):
        from adapters.wav2vec2_base import Wav2Vec2BaseAdapter
        a = Wav2Vec2BaseAdapter()
        a.load()
        smoke(a, "wav2vec2-base")

    if which in ("all", "ishiki"):
        from adapters.ishiki_deepfake import IshikiDeepfakeAdapter
        a = IshikiDeepfakeAdapter()
        a.load()
        smoke(a, "ishiki-318M")

    print("\n全部冒烟测试通过 ✓")


if __name__ == "__main__":
    main()
