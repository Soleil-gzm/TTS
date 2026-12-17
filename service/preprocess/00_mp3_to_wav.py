"""00_mp3_to_wav：把 fake_tts 数据集的 mp3 转成 8k 单声道 16bit PCM wav。

为什么要这步：
  - 03_label_speech.py 只读 wav（wave.open），不支持 mp3
  - 输出目录结构必须是 data_root/<cat>/*.wav，所以放到 fake_tts/fake/ 下

用法（先 conda activate tts-env）:
    cd /home/zimeng/work/projects/TTS/service/preprocess
    python 00_mp3_to_wav.py

输出：
    dataset/fake_tts/fake/tts_000.wav  ... tts_099.wav  (8k 单声道 16bit PCM)
"""
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

SRC_DIR = Path("/home/zimeng/work/projects/TTS/dataset/fake_tts")
DST_DIR = Path("/home/zimeng/work/projects/TTS/dataset/fake_tts/fake")
TARGET_SR = 8000  # 03_label_speech.py 的 EXPECT_SR


def convert_one(mp3_path: Path, wav_path: Path) -> None:
    raw, sr = sf.read(str(mp3_path), dtype="float32", always_2d=True)
    # 立体声 -> 单声道
    if raw.shape[1] > 1:
        raw = raw.mean(axis=1)
    else:
        raw = raw[:, 0]
    # 重采样到 8k
    if sr != TARGET_SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), TARGET_SR)
        raw = resample_poly(raw, TARGET_SR // g, int(sr) // g).astype(np.float32)
    # float [-1,1] -> int16
    pcm16 = (np.clip(raw, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TARGET_SR)
        w.writeframes(pcm16.tobytes())


def main():
    DST_DIR.mkdir(parents=True, exist_ok=True)
    mp3s = sorted(SRC_DIR.glob("*.mp3"))
    if not mp3s:
        raise FileNotFoundError(f"没找到 mp3: {SRC_DIR}")
    print(f"待转换 {len(mp3s)} 个 mp3 -> {DST_DIR}")
    for i, mp3 in enumerate(mp3s):
        wav = DST_DIR / (mp3.stem + ".wav")
        convert_one(mp3, wav)
        if (i + 1) % 20 == 0:
            print(f"  进度: {i+1}/{len(mp3s)}")
    print(f"完成。输出目录: {DST_DIR}")


if __name__ == "__main__":
    main()
