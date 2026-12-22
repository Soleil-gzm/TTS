"""wav2vec2 deepfake 检测微调脚本（基于 manifest 切分）。

流程：
  1. 读 prepare_splits.py 产出的 train.jsonl / val.jsonl
     每行: {"file_name", "category", "duration_sec", "segments": [{start_sec, end_sec}, ...]}
  2. 对每条音频：从 VAD 有效语音段起点（segments[0].start_sec）开始滑窗切 1 秒
     → 避免切到静音/彩铃
  3. 加载 base 模型（deepfake-audio-detector-wav2vec2），类别数=2
  4. 冻结 CNN 前端（省显存、防过拟合），只训 Transformer + 分类头
  5. 用 val 集每个 epoch 评估，存最佳 checkpoint
  6. 保存到 <output_dir>，之后在 service_config.yaml 里改 model_dir 指向它

注意：
  - 标签语义与原模型严格对齐：0=fake, 1=real（id2label 写死）
  - 窗口大小 16000（1 秒@16k）与原训练一致，别改
  - 滑窗起点 = segments[0].start_sec（有效语音段开头），不读 0 秒

用法（Linux/GPU 服务器）：
  cd /home/zimeng/work/projects/TTS/training
  python train_wav2vec2.py \
      --train_windows_jsonl ../dataset/data_cluster_set/windows/train_windows.jsonl \
      --val_windows_jsonl   ../dataset/data_cluster_set/windows/val_windows.jsonl \
      --data_root ../dataset/data_cluster_set \
      --base_model ../models/deepfake-audio-detector-wav2vec2 \
      --output_dir ../models/my-deepfake-detector

  训练超参（epochs / batch_size / lr / warmup / 策略等）直接改 main() 里的
  TrainingArguments，不走命令行。
"""
import argparse
import json
import os
from pathlib import Path

import librosa
import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    Trainer,
    TrainingArguments,
)

# 与原模型 config.json 严格对齐：0=fake, 1=real
ID2LABEL = {0: "fake", 1: "real"}
LABEL2ID = {"fake": 0, "real": 1}

SR = 16000
WIN = 16000   # 1 秒窗口（与原训练一致，不要改）
HOP = 8000    # 0.5 秒步长（窗口重叠 50%）


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def build_windows_from_manifest(
    jsonl_paths: dict[str, str],   # {"fake": "train_fake.jsonl", "real": "train_real.jsonl"}
    wav_dir_by_category: dict[str, str],   # {"fake": "/path/to/fake_tts", "real": "..."}
    win: int = WIN,
    hop: int = HOP,
) -> list[dict]:
    """从多个 manifest jsonl 读样本 → 对每条音频的**所有 VAD 段**滑窗切片 → 打标签。

    关键：一条通话可能有多段有效语音（segments 有多个元素），
    每段都从自己的起点开始切 1 秒窗，不只是 segments[0]。

    输出: [{"input_array": np.ndarray(16000,), "label": int}, ...]
    """
    windows = []
    skipped = 0

    for category, jsonl_path in jsonl_paths.items():
        label_id = LABEL2ID[category]
        wav_dir = Path(wav_dir_by_category[category])
        rows = load_jsonl(jsonl_path)

        for entry in rows:
            wav_path = wav_dir / entry["file_name"]
            if not wav_path.exists():
                print(f"  [skip] 文件不存在: {wav_path}")
                skipped += 1
                continue

            try:
                wav, _ = librosa.load(str(wav_path), sr=SR, mono=True)
            except Exception as e:
                print(f"  [skip] {wav_path.name}: {e}")
                skipped += 1
                continue

            wav = wav.astype(np.float32)

            # ---- 遍历所有有效语音段，每段独立滑窗 ----
            for seg in entry.get("segments", []):
                start_sample = int(seg["start_sec"] * SR)
                end_sample = int(seg["end_sec"] * SR) if "end_sec" in seg else len(wav)
                speech = wav[start_sample:end_sample]

                # 短于 1 秒：补零成一个窗口
                if len(speech) < win:
                    chunk = np.zeros(win, dtype=np.float32)
                    chunk[: len(speech)] = speech
                    windows.append({"input_array": chunk, "label": label_id})
                    continue

                # 长于 1 秒：从有效语音起点开始滑窗
                for s in range(0, len(speech) - win + 1, hop):
                    windows.append({"input_array": speech[s:s + win], "label": label_id})

        print(f"  {category}: {jsonl_path} → 累计 {len(windows)} 窗口")

    print(f"  合计 {len(windows)} 个窗口 (skipped={skipped})")
    return windows


# ---------------- 06 windows jsonl 模式 ----------------
# 06_sliding_window.py 产出的格式:
#   {"file_name": "x.wav", "src_rel_path": "train/fake/x.wav",
#    "category": "fake", "start_sec": 0.0, "end_sec": 1.0, "speech_ratio": 0.74}


def build_windows_from_windows_jsonl(
    windows_jsonl: str,
    data_root: str,
    win: int = WIN,
) -> list[dict]:
    """读 06 产出的 windows jsonl，每行一条预切好的 1s 窗。

    直接按 start_sec / end_sec 从 wav 里切片，不再自己滑窗。
    短于 win 的 pad 到 win。

    Args:
        windows_jsonl: 06 的 windows jsonl 路径
        data_root: data_cluster_set 根目录（wav hardlink 所在处）
        win: 窗长（采样点），默认 16000 = 1s

    Returns:
        [{"input_array": np.ndarray(16000,), "label": int}, ...]
    """
    rows = load_jsonl(windows_jsonl)
    data_root = Path(data_root)
    windows = []
    skipped = 0

    # 缓存已加载的 wav（同一条 wav 的多个窗复用）
    wav_cache: dict[str, np.ndarray] = {}

    for entry in rows:
        category = entry["category"]
        if category not in LABEL2ID:
            continue
        label_id = LABEL2ID[category]

        wav_path = data_root / entry["src_rel_path"]
        wav_key = str(wav_path)

        # 复用缓存
        if wav_key not in wav_cache:
            if not wav_path.exists():
                skipped += 1
                continue
            try:
                wav, _ = librosa.load(str(wav_path), sr=SR, mono=True)
                wav_cache[wav_key] = wav.astype(np.float32)
            except Exception as e:
                print(f"  [skip] {wav_path.name}: {e}")
                skipped += 1
                continue

        wav = wav_cache[wav_key]

        start_sample = int(entry["start_sec"] * SR)
        end_sample = int(entry["end_sec"] * SR)
        chunk = wav[start_sample:end_sample]

        # pad 到 win
        if len(chunk) < win:
            padded = np.zeros(win, dtype=np.float32)
            padded[: len(chunk)] = chunk
            chunk = padded

        windows.append({"input_array": chunk, "label": label_id})

    print(f"  {windows_jsonl} → {len(windows)} 窗口 (skipped={skipped})")
    return windows


def main():
    ap = argparse.ArgumentParser()
    # 模式 1: manifest 模式（原）
    ap.add_argument("--train_fake_jsonl", default=None)
    ap.add_argument("--train_real_jsonl", default=None)
    ap.add_argument("--val_fake_jsonl", default=None)
    ap.add_argument("--val_real_jsonl", default=None)
    ap.add_argument("--wav_dir_fake", default=None)
    ap.add_argument("--wav_dir_real", default=None)
    # 模式 2: windows jsonl 模式（06 产出）
    ap.add_argument("--train_windows_jsonl", default=None,
                    help="06 的 train_windows.jsonl")
    ap.add_argument("--val_windows_jsonl", default=None,
                    help="06 的 val_windows.jsonl")
    ap.add_argument("--data_root", default=None,
                    help="data_cluster_set 根目录（windows 模式用）")
    # 通用
    ap.add_argument("--base_model", default="../models/deepfake-audio-detector-wav2vec2")
    ap.add_argument("--output_dir", default="../models/my-deepfake-detector")
    ap.add_argument("--freeze_cnn", action="store_true", default=True,
                    help="冻结 CNN 前端（默认开，省显存防过拟合）")
    ap.add_argument("--no_freeze_cnn", dest="freeze_cnn", action="store_false")
    args = ap.parse_args()

    # ---- 模式判定 ----
    windows_mode = bool(args.train_windows_jsonl and args.val_windows_jsonl and args.data_root)
    if windows_mode:
        print(f"模式: windows jsonl（06 产出）")
        print(f"  train: {args.train_windows_jsonl}")
        print(f"  val:   {args.val_windows_jsonl}")
        print(f"  data_root: {args.data_root}")
    else:
        print(f"模式: manifest（原）")
        wav_dir_by_category = {"fake": args.wav_dir_fake, "real": args.wav_dir_real}
        train_jsonls = {"fake": args.train_fake_jsonl, "real": args.train_real_jsonl}
        val_jsonls = {"fake": args.val_fake_jsonl, "real": args.val_real_jsonl}

    # ---- 1. 加载特征提取器（与原模型一致）----
    extractor = AutoFeatureExtractor.from_pretrained(args.base_model)

    # ---- 2. 构建窗口数据集 ----
    if windows_mode:
        print("构建训练窗口（从 06 windows jsonl 读）...")
        train_rows = build_windows_from_windows_jsonl(args.train_windows_jsonl, args.data_root)
        print("构建验证窗口...")
        val_rows = build_windows_from_windows_jsonl(args.val_windows_jsonl, args.data_root)
    else:
        print("构建训练窗口（遍历所有 VAD 段滑窗）...")
        train_rows = build_windows_from_manifest(train_jsonls, wav_dir_by_category)
        print("构建验证窗口...")
        val_rows = build_windows_from_manifest(val_jsonls, wav_dir_by_category)

    train_ds = Dataset.from_list(train_rows)
    val_ds = Dataset.from_list(val_rows)

    def preprocess(batch):
        vals = []
        for x in batch["input_array"]:
            v = extractor(x, sampling_rate=SR).input_values[0]
            # 固定截断/pad 到 16000，保证所有样本长度一致
            if len(v) > 16000:
                v = v[:16000]
            elif len(v) < 16000:
                v = np.pad(v, (0, 16000 - len(v)))
            vals.append(v)
        batch["input_values"] = vals
        batch["labels"] = batch["label"]
        return batch

    train_ds = train_ds.map(preprocess, batched=True, remove_columns=["input_array", "label"])
    val_ds = val_ds.map(preprocess, batched=True, remove_columns=["input_array", "label"])

    # ---- 3. 加载模型 ----
    print(f"加载 base 模型: {args.base_model}")
    model = AutoModelForAudioClassification.from_pretrained(
        args.base_model,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    if args.freeze_cnn:
        model.freeze_feature_encoder()
        print("已冻结 CNN 前端（只训 Transformer + 分类头）")

    # ---- 4. 训练 ----
    training_args = TrainingArguments(
        output_dir=args.output_dir + "_ckpt",
        logging_dir=args.output_dir + "_ckpt/runs",  # TensorBoard 事件文件目录（会自动建子目录）
        per_device_train_batch_size=8,   # 单卡训练 batch
        per_device_eval_batch_size=8,    # 单卡评估 batch
        num_train_epochs=5,
        learning_rate=1e-4,
        warmup_ratio=0.1,              # 前 10% 步数线性预热，避免前期大 lr 破坏预训练权重
        fp16=torch.cuda.is_available(),
        evaluation_strategy="steps",   # transformers 4.40 用 evaluation_strategy
        eval_steps=50,                 # 每 50 step 验证一次
        save_strategy="steps",         # 必须与 evaluation_strategy 一致，否则 load_best_model_at_end 报错
        save_total_limit=1,            # 只保留最新 checkpoint（最佳 checkpoint 由 Trainer 保护）
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=50,
        report_to=["tensorboard"],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )

    print("开始训练...")
    trainer.train()

    # ---- 5. 保存最终模型 ----
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    extractor.save_pretrained(args.output_dir)
    print(f"\n训练完成，模型已保存到: {args.output_dir}")
    print(f"下一步: 把 service/configs/service_config.yaml 里的 model.model_dir 改成这个路径")


if __name__ == "__main__":
    main()
