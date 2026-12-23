"""wav2vec2 deepfake 检测微调脚本（基于 manifest 切分）。

流程：
  1. 读 07_split_dataset.py 产出的 train.jsonl / val.jsonl
     每行: {"file_name", "category", "duration_sec", "segments": [{start_sec, end_sec}, ...]}
  2. 对每条音频：从 VAD 有效语音段起点（segments[0].start_sec）开始滑窗切 1 秒
     → 避免切到静音/彩铃
  3. 加载 base 模型（deepfake-audio-detector-wav2vec2），类别数=2
  4. 冻结 CNN 前端（省显存、防过拟合），只训 Transformer + 分类头
  5. 用 val 集每个 epoch 评估，存最佳 checkpoint
  6. 保存到 <output_dir>，之后在 service_config.yaml 里改 model_dir 指向它

注意：
  - 标签语义与原模型严格对齐：0=fake, 1=real（由 jsonl 的 label 字段给出）
  - 窗口大小 16000（1 秒@16k）与原训练一致，别改
  - 滑窗起点 = segments[0].start_sec（有效语音段开头），不读 0 秒

用法（Linux/GPU 服务器）：
  cd /home/zimeng/work/projects/TTS/training
  python train_wav2vec2.py \
      --train_windows_jsonl ../dataset/ds_v1/manifests/train.jsonl \
      --val_windows_jsonl   ../dataset/ds_v1/manifests/val.jsonl \
      --test_windows_jsonl  ../dataset/ds_v1/manifests/test.jsonl \
      --data_root ../dataset/ds_v1/wav

产物布局（每次运行独立目录，不会互相覆盖）：
  <runs_root>/<run_name>/model/              最终模型（service_config 指向这里）
                        /ckpt/               checkpoint
                        /tb/                 TensorBoard 事件
                        /test_metrics.json   test 集指标

  run_name 默认由实际超参自动生成：lr3e-5_ep2_bs8_<时间戳>
  想自定义就加 --run_name xxx（同名目录已存在会直接报错）

  训练超参统一改文件顶部的 NUM_EPOCHS / BATCH_SIZE / LR / EVAL_STEPS，
  不走命令行，run 名也会跟着自动变。
"""
import argparse
import json
import sys
from datetime import datetime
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

# 指标计算与 service 侧共用同一份实现（service/metrics.py），避免口径不一致
_SERVICE_DIR = Path(__file__).resolve().parent.parent / "service"
if not (_SERVICE_DIR / "metrics.py").exists():
    raise ImportError(
        f"找不到公共指标模块 {_SERVICE_DIR / 'metrics.py'}："
        f"training/ 与 service/ 必须位于同一项目根下并保持平级。"
        f"当前脚本位置: {Path(__file__).resolve()}"
    )
sys.path.insert(0, str(_SERVICE_DIR))
from metrics import metrics_from_scores, roc_auc  # noqa: E402

# 与原模型 config.json 严格对齐：0=fake, 1=real
ID2LABEL = {0: "fake", 1: "real"}
LABEL2ID = {"fake": 0, "real": 1}

SR = 16000
WIN = 16000   # 1 秒窗口（与原训练一致，不要改）
HOP = 8000    # 0.5 秒步长（窗口重叠 50%）

# ---------------- 训练超参（唯一来源）----------------
# run 名与 TrainingArguments 都取自这里，保证"目录名"和"实际配置"永远一致。
# lr=1e-4 / 5 epoch 会把模型打崩（train loss 与 eval loss 同步升到 ln2），别调回去。
NUM_EPOCHS = 2
BATCH_SIZE = 8
LR = 1e-5
EVAL_STEPS = 50   # eval 与 save 共用同一间隔，避免最优点不是存盘点而被跳过


def format_lr(lr: float) -> str:
    """把学习率压成短名：3e-05 → '3e-5'，1e-04 → '1e-4'。"""
    return f"{lr:.0e}".replace("e-0", "e-")


def make_run_name(lr: float, epochs: int, batch_size: int) -> str:
    """由实际超参生成 run 名，如 lr3e-5_ep2_bs8_20261222_134501。

    追加时间戳保证同名配置可重复跑（对比 seed / 数据版本）时不撞目录。
    """
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"lr{format_lr(lr)}_ep{epochs}_bs{batch_size}_{stamp}"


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


# ---------------- 07 windows jsonl 模式 ----------------
# 07_split_dataset.py 产出的格式:
#   {"file_name": "x.wav", "src_rel_path": "fake/x.wav", "label": 0,
#    "category": "fake", "cluster_tag": "fake_c0", "split": "train",
#    "start_sec": 0.0, "end_sec": 1.0, "speech_ratio": 0.74}
# 标签语义由 jsonl 的 label 字段给出（YAML 里配置，需与模型 id2label 对齐）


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
        if "label" not in entry:
            raise KeyError(
                f"{windows_jsonl} 的记录缺少 label 字段；"
                f"请用新版 07_split_dataset.py 重新生成"
            )
        label_id = int(entry["label"])
        if label_id not in ID2LABEL:
            raise ValueError(f"label={label_id} 不在 ID2LABEL {ID2LABEL} 中")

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


def evaluate_on_test(
    model_dir: str,
    test_windows_jsonl: str,
    data_root: str,
    batch_size: int = 64,
    threshold: float = 0.5,
) -> dict:
    """加载已保存的模型，在 test 集上算指标。

    重新从 model_dir 读盘，而不是复用内存里的 model —— 这样验证的是
    "实际保存下来的那份权重"，能顺带发现保存环节的问题。

    test 集全程不参与训练和 checkpoint 选择，只在这里用一次。
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = AutoFeatureExtractor.from_pretrained(model_dir)
    model = AutoModelForAudioClassification.from_pretrained(model_dir).to(device).eval()

    # 从 config.id2label 找 fake 列，和推理端 adapter 的逻辑保持一致
    fake_idx = next(
        (int(i) for i, lab in model.config.id2label.items() if "fake" in str(lab).lower()),
        LABEL2ID["fake"],
    )

    rows = build_windows_from_windows_jsonl(test_windows_jsonl, data_root)
    if not rows:
        raise ValueError(f"test 集为空: {test_windows_jsonl}")

    probs, labels = [], []
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        vals = []
        for r in batch:
            v = extractor(r["input_array"], sampling_rate=SR).input_values[0]
            # 与训练时 preprocess 完全一致的截断/补齐，否则无法 stack 成 batch
            if len(v) > WIN:
                v = v[:WIN]
            elif len(v) < WIN:
                v = np.pad(v, (0, WIN - len(v)))
            vals.append(v)
        inputs = torch.from_numpy(np.stack(vals).astype(np.float32)).to(device)
        with torch.no_grad():
            logits = model(input_values=inputs).logits          # (B, 2)
            p = torch.softmax(logits, dim=-1)[:, fake_idx]       # fake 列概率
        probs.extend(p.cpu().numpy().tolist())
        labels.extend([r["label"] for r in batch])

    probs = np.asarray(probs)
    labels = np.asarray(labels)

    # labels 已是模型 config 的坐标系（0=fake / 1=real），与 metrics.FAKE_ID 一致，
    # 直接传，不需要翻转
    m = metrics_from_scores(labels, probs, threshold)
    # 与阈值无关的整体区分能力：阈值扫描前就能看出"模型是否真学到了差异"
    auc = roc_auc(labels, probs)

    return {
        "model_dir": str(model_dir),
        "test_windows_jsonl": str(test_windows_jsonl),
        "threshold": threshold,
        "n_samples": m["n"],
        "roc_auc": auc,
        "accuracy": m["accuracy"],
        "fake_precision": m["precision"],
        "fake_recall": m["recall"],
        "fake_f1": m["f1"],
        "confusion": {"tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"]},
    }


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
    ap.add_argument("--runs_root", default="../models/runs",
                    help="实验根目录，每次运行在其下建 <run_name>/{model,ckpt,tb}")
    ap.add_argument("--run_name", default=None,
                    help="本次运行名，默认用时间戳；同名目录已存在则直接报错")
    ap.add_argument("--test_windows_jsonl", default=None,
                    help="06 的 test_windows.jsonl，给了就在训练结束后跑 test 指标")
    ap.add_argument("--freeze_cnn", action="store_true", default=True,
                    help="冻结 CNN 前端（默认开，省显存防过拟合）")
    ap.add_argument("--no_freeze_cnn", dest="freeze_cnn", action="store_false")
    args = ap.parse_args()

    # ---- 0. 运行目录（每次运行独立，已存在直接报错，绝不静默覆盖）----
    # 不传 --run_name 时按实际超参自动命名，避免名字和配置对不上
    run_name = args.run_name or make_run_name(LR, NUM_EPOCHS, BATCH_SIZE)
    run_dir = Path(args.runs_root) / run_name
    if run_dir.exists():
        raise FileExistsError(f"运行目录已存在，拒绝覆盖: {run_dir}（换一个 --run_name）")
    model_out = run_dir / "model"
    ckpt_dir = run_dir / "ckpt"
    tb_dir = run_dir / "tb"
    print(f"运行名: {run_name}")
    print(f"  超参: lr={LR:g} epochs={NUM_EPOCHS} batch={BATCH_SIZE} eval/save_steps={EVAL_STEPS}")
    print(f"  产物目录: {run_dir}")
    print(f"  模型: {model_out} | ckpt: {ckpt_dir} | tb: {tb_dir}")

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
        output_dir=str(ckpt_dir),
        logging_dir=str(tb_dir),           # TensorBoard 事件目录（每次运行独立）
        run_name=run_name,                 # TensorBoard 里显示的名字
        per_device_train_batch_size=BATCH_SIZE,   # 单卡训练 batch
        per_device_eval_batch_size=BATCH_SIZE,    # 单卡评估 batch
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LR,
        warmup_ratio=0.1,              # 前 10% 步数线性预热，避免前期大 lr 破坏预训练权重
        fp16=torch.cuda.is_available(),
        evaluation_strategy="steps",   # transformers 4.40 用 evaluation_strategy
        eval_steps=EVAL_STEPS,         # 每 N step 验证一次
        save_strategy="steps",         # 必须与 evaluation_strategy 一致，否则 load_best_model_at_end 报错
        save_steps=EVAL_STEPS,         # 与 eval 对齐：否则最优点不是存盘点，会被 load_best_model_at_end 跳过
        save_only_model=True,          # 只存权重（380MB），不存 optimizer（+723MB）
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

    # ---- 5. 保存最终模型（最佳 checkpoint 权重已在 load_best_model_at_end 时载入）----
    model_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(model_out))
    extractor.save_pretrained(str(model_out))
    print(f"\n训练完成，模型已保存到: {model_out}")

    # ---- 6. test 集评估（test 全程不参与训练与选模，只用这一次）----
    if args.test_windows_jsonl:
        if not args.data_root:
            raise ValueError("跑 test 评估需要同时提供 --data_root")
        print("\n在 test 集上评估最终模型（只读盘加载，验证保存下来的权重）...")
        metrics = evaluate_on_test(str(model_out), args.test_windows_jsonl, args.data_root)
        metrics_path = run_dir / "test_metrics.json"
        metrics_path.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"  n={metrics['n_samples']} AUC={metrics['roc_auc']:.4f} "
              f"acc={metrics['accuracy']:.4f} "
              f"fake_P={metrics['fake_precision']:.4f} fake_R={metrics['fake_recall']:.4f} "
              f"fake_F1={metrics['fake_f1']:.4f}")
        print(f"  混淆矩阵: {metrics['confusion']}")
        print(f"  已写入: {metrics_path}")

    print(f"\n产物目录: {run_dir}")
    print(f"下一步: 把 service/configs/service_config.yaml 里的 model.model_dir 改成 {model_out}")
    print(f"看曲线: tensorboard --logdir {args.runs_root} --port 6006")


if __name__ == "__main__":
    main()
