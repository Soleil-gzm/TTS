# data_left_no_ring 数据集"有效语音段"标签设计笔记

> 写于 1217。背景：`dataset/data_left_no_ring/{fake,real}/*.wav`（各 500 条，8kHz/单声道/16bit，已去响铃）需要打标签，标出每条 wav 里真实有效的人声起止时间，方便后人训练/清洗使用。
> 这篇记录：标签字段设计 + 三种 VAD 方法的取舍 + 10 条样本 A/C 对比结论。

---

## 一、数据现状（已实测）

| 项 | 值 |
|---|---|
| 总数 | fake 500 + real 500 = 1000 条 |
| 格式 | 8kHz / 单声道 / 16bit PCM |
| 时长 | 10~59s，平均 27s，中位数 25.8s |
| 环境 | 新建 conda env `tts-env`（python 3.10），依赖见 `service/preprocess/requirements.txt` |

**环境决策（1217 更新）**：
- tts-env 服务整个项目，`service/` 推理也用它，不另建环境
- torch 对齐项目已验证的稳定版 **2.1.2+cu121**（与 xtuner-env 一致，4090 实测 `cuda.is_available()=True`），不追新
- 安装：`conda run -n tts-env pip install torch==2.1.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121`
- **只读承诺**：打标签全程 `wave.open(path,'rb')` 只读，绝不修改/覆盖/删除原 wav；输出只写 JSONL

---

## 二、标签字段设计（最终采纳）

每条 wav 一行 JSON，输出分文件：`manifest_fake.jsonl` / `manifest_real.jsonl`。

```json
{
  "file_name": "ygxt_20261205153504_2253_15755059652.wav",
  "category": "fake",
  "sample_rate": 8000,
  "channels": 1,
  "duration_sec": 23.25,
  "num_segments": 1,
  "segments": [{"start_sec": 0.42, "end_sec": 21.87}],
  "speech_ratio": 0.92,
  "head_silence_sec": 0.42,
  "tail_silence_sec": 1.38,
  "vad": {"method": "webrtcvad", "aggressiveness": 2, "frame_ms": 30,
          "min_seg_ms": 200, "min_silence_merge_ms": 300, "pad_ms": 40},
  "warnings": []
}
```

**字段为什么这么定**：

| 字段 | 作用 |
|---|---|
| `file_name` / `category` | 主键，category 直接用目录名 |
| `sample_rate` / `channels` | 后人读 wav 不用再猜格式 |
| `duration_sec` | 按 wav 头实算总时长 |
| `num_segments` / `segments` | **核心**：几段有效人声、每段 (start, end)，秒，3 位小数 |
| `speech_ratio` | 有效人声占比，一眼筛掉"基本全静音"的坏样本 |
| `head_silence_sec` / `tail_silence_sec` | 头尾静音长度，提示要不要裁边 |
| `vad` | **算法+超参数快照**——标签可复现、可质疑的关键，半年后没人知道 start 怎么算的 |
| `warnings` | 异常标记（`no_speech_detected`、格式不符等），**不静默**，标出来给人看 |

**刻意不塞进标签的**：文件名里的通话时间、被叫号码——那是原始录音元数据，后人用文件名 join 回原始 JSON 即可，避免双份维护。

---

## 三、三种 VAD 方法对比

### 方法 A：WebRTC VAD（webrtcvad 库）
- 谷歌开源，**专为 8kHz 电话语音设计**，逐 10/20/30ms 帧判人声
- 轻、快、无 GPU、CPU 秒级跑完 1000 条
- 平滑策略：前后各延 40ms 保护边；<200ms 短段丢弃；段间隔 <300ms 合并
- **实测问题**：aggressiveness=2 时把停顿/呼吸切碎，很多文件出现 10~20 段，speech_ratio 偏低（0.3~0.4）

### 方法 B：纯能量阈值（numpy RMS）
- 分帧 RMS，按文件自身底噪自适应定阈值
- 零依赖，但误判多：电流声、合成音频底噪、远场小声都算不准
- **结论**：不采用，仅作为兜底参考

### 方法 C：Silero VAD（torch 模型）
- 精度最高，能区分"人声 vs 噪声/音乐"，输出概率再二值化
- 代价：要装 torch（CPU 版约 200MB），8k 模型固定 512 点/帧（64ms）
- **待 10 条样本对比后定最终方案**

---

## 四、A vs C 对比结论（待补）

> 跑完 10 条样本（5 fake + 5 real）后，把两种方法的段数、speech_ratio、起止点差异填在这里。
> 对比命令：
> ```
> conda run -n tts-env python service/preprocess/label_speech_segments.py --compare --compare-n 5
> ```

---

## 五、日常操作速查

```
【环境】（tts-env 服务整个项目，service/ 也用它）
    conda activate tts-env
    # 或：conda run -n tts-env python ...
    # torch=2.1.2+cu121（4090 GPU，与 xtuner-env 同版本）

【全量打标签】（默认 webrtcvad，输出到 data_left_no_ring/）
    cd /home/zimeng/work/projects/TTS/service
    conda run -n tts-env python preprocess/label_speech_segments.py

【10 条 A/C 对比】
    conda run -n tts-env python preprocess/label_speech_segments.py --compare --compare-n 5

【换 silero 全量】
    conda run -n tts-env python preprocess/label_speech_segments.py --method silero
```

**输出文件**：
- `dataset/data_left_no_ring/manifest_fake.jsonl`
- `dataset/data_left_no_ring/manifest_real.jsonl`
- 对比模式额外产出 `compare_webrtcvad_*.jsonl` / `compare_silero_*.jsonl`
