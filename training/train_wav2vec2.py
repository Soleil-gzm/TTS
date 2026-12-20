"""wav2vec2 deepfake 检测微调脚本。

流程：
  1. 从 <train_dir>/<label>/*.wav 读原始音频（16kHz 重采样）
  2. 滑窗切 1 秒窗口（步长 0.5 秒），每个窗口打整条音频的标签
  3. 加载 base 模型（deepfake-audio-detector-wav2vec2），类别数=2
  4. 冻结 CNN 前端（省显存、防过拟合），只训 Transformer + 分类头
  5. 用 val 集每个 epoch 评估，存最佳 checkpoint
  6. 保存到 <output_dir>，之后在 wav2vec2_base.py 里改 MODEL_DIR 指向它

注意：
  - 标签语义与原模型严格对齐：0=fake, 1=real（id2label 写死）
  - 窗口大小 16000（1 秒@16k）与原训练一致，别改
  - 数据划分必须先跑 prepare_splits.py，保证 train/val 文件不重叠

用法（Linux/GPU 服务器）：
  cd /home/zimeng/work/projects/TTS/training
  python train_wav2vec2.py \
      --train_dir ../dataset/tts_splits/train \
      --val_dir    ../dataset/tts_splits/val \
      --base_model ../models/deepfake-audio-detector-wav2vec2 \
      --output_dir ../models/my-deepfake-detector \
      --epochs 5 --batch_size 8 --lr 1e-4
"""
import argparse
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


def build_windows(split_dir: str, win: int = WIN, hop: int = HOP) -> list[dict]:
    """从 <split_dir>/<label>/*.wav 读文件 → 滑窗切片 → 打标签。

    返回: [{"input_array": np.ndarray(16000,), "label": int}, ...]
    """
    rows = []
    split_dir = Path(split_dir)

    for label_name, label_id in LABEL2ID.items():
        folder = split_dir / label_name
        if not folder.is_dir():
            print(f"[warn] 缺少目录: {folder}，跳过")
            continue

        files = sorted([p for p in folder.iterdir() if p.suffix.lower() == ".wav"])
        print(f"  {label_name}: {len(files)} 个文件")

        for fp in files:
            try:
                wav, _ = librosa.load(str(fp), sr=SR, mono=True)
            except Exception as e:
                print(f"  [skip] {fp.name}: {e}")
                continue

            wav = wav.astype(np.float32)

            # 短于 1 秒：直接补零成一个窗口
            if len(wav) < win:
                chunk = np.zeros(win, dtype=np.float32)
                chunk[: len(wav)] = wav
                rows.append({"input_array": chunk, "label": label_id})
                continue

            # 长于 1 秒：滑窗切片
            for start in range(0, len(wav) - win + 1, hop):
                rows.append({"input_array": wav[start:start + win], "label": label_id})

    print(f"  共切出 {len(rows)} 个窗口")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", required=True, help="含 fake/ real/ 子目录")
    ap.add_argument("--val_dir", required=True, help="验证集目录（同结构）")
    ap.add_argument("--base_model", default="../models/deepfake-audio-detector-wav2vec2")
    ap.add_argument("--output_dir", default="../models/my-deepfake-detector")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--freeze_cnn", action="store_true", default=True,
                    help="冻结 CNN 前端（默认开，省显存防过拟合）")
    ap.add_argument("--no_freeze_cnn", dest="freeze_cnn", action="store_false")
    args = ap.parse_args()

    # ---- 1. 加载特征提取器（与原模型一致）----
    extractor = AutoFeatureExtractor.from_pretrained(args.base_model)

    # ---- 2. 构建窗口数据集 ----
    print("构建训练窗口...")
    train_rows = build_windows(args.train_dir)
    print("构建验证窗口...")
    val_rows = build_windows(args.val_dir)

    train_ds = Dataset.from_list(train_rows)
    val_ds = Dataset.from_list(val_rows)

    def preprocess(batch):
        batch["input_values"] = [
            extractor(x, sampling_rate=SR).input_values[0] for x in batch["input_array"]
        ]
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
        ignore_mismatched_sizes=True,   # 类别数不变其实用不到，但安全起见
    )

    if args.freeze_cnn:
        model.freeze_feature_encoder()
        print("已冻结 CNN 前端（只训 Transformer + 分类头）")

    # ---- 4. 训练 ----
    training_args = TrainingArguments(
        output_dir=args.output_dir + "_ckpt",
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=50,
        report_to=[],   # 不用 wandb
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
    print(f"下一步: 把 service/adapters/wav2vec2_base.py 里的 MODEL_DIR 改成这个路径")


if __name__ == "__main__":
    main()
