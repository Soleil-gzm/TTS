"""二分类（fake / real）指标计算：全项目唯一口径。

此前混淆矩阵 / 精确率 / 召回率在三处各写了一遍，分母和容错规则都不一致：

  - training/train_wav2vec2.py::evaluate_on_test   训练后 test 评估
  - service/benchmark/log_writer.py::finalize      benchmark 汇总
  - service/benchmark/eval_thresholds.py           阈值扫描

现在统一走这里，避免"同一个模型在训练脚本和 benchmark 里算出不同指标"。

标签坐标系：以模型 config.json 的 label2id 为准 —— 0=fake, 1=real。
  {
    "id2label": {"0": "fake", "1": "real"},
    "label2id": {"fake": "0", "real": "1"}
  }
注意 0 才是正类（fake），与"正类=1"的常见习惯相反，因此所有用到 0/1 的
地方一律走 FAKE_ID / REAL_ID 常量，禁止写裸字面量。

约定：
  - 正类 = fake（TTS / AI 合成），对应 FAKE_ID=0；负类 = real，对应 REAL_ID=1
  - 字符串标签 "fake"/"real" 会自动映射成 0/1；
    其它任何值（拼写错误、3 类标签、None、bool）直接抛 ValueError，不静默归类。
    bool 特意拒绝：它是 int 的子类，True→1(real) / False→0(fake) 的隐式转换
    与"True=是 fake"的直觉相反，静默放行会把整套指标反转且不报错
  - 分数 = fake 概率（softmax 的 fake 列）；score >= threshold 判为 fake，
    与适配器的 decision_score 口径一致
"""
from __future__ import annotations

import numpy as np

POSITIVE = "fake"
NEGATIVE = "real"

# 与 models/deepfake-audio-detector-wav2vec2/config.json 的 label2id 严格一致
FAKE_ID = 0
REAL_ID = 1

_STR_TO_ID = {POSITIVE: FAKE_ID, NEGATIVE: REAL_ID}


def to_binary_labels(labels) -> np.ndarray:
    """把标签统一成 int 数组（0=fake, 1=real）。非法值直接抛错。"""
    raw = np.asarray(labels).ravel().tolist()
    out: list[int] = []
    bad: list[str] = []
    for v in raw:
        if isinstance(v, str):
            if v in _STR_TO_ID:
                out.append(_STR_TO_ID[v])
            else:
                bad.append(v)
        elif isinstance(v, (bool, np.bool_)):
            # 不转换：True/False 与 fake/real 没有公认对应关系，静默转换必然埋雷
            bad.append(repr(v))
        elif isinstance(v, (int, np.integer)):
            if int(v) in (FAKE_ID, REAL_ID):
                out.append(int(v))
            else:
                bad.append(str(v))
        else:
            bad.append(repr(v))
    if bad:
        raise ValueError(
            f"标签只允许 'fake'/'real' 或 {FAKE_ID}/{REAL_ID}，发现非法值: {sorted(set(bad))}。"
            f"请检查 manifest 是否存在拼写错误或未支持的类别。"
            f"（bool 同样不接受：True 与 fake 的对应关系有歧义，请显式传 'fake'/'real' 或 {FAKE_ID}/{REAL_ID}）"
        )
    return np.asarray(out, dtype=int)


def metrics_from_preds(labels, preds) -> dict:
    """由真值标签和已判定的预测标签算全套指标。

    返回扁平 dict：n / tp / fn / fp / tn / accuracy / precision / recall /
    f1 / fpr / specificity / balanced_accuracy。
    其中 precision、recall、f1 都是针对 fake（正类）的。
    """
    y = to_binary_labels(labels)
    p = to_binary_labels(preds)
    if len(y) != len(p):
        raise ValueError(f"labels 与 preds 长度不一致: {len(y)} vs {len(p)}")

    tp = int(np.sum((p == FAKE_ID) & (y == FAKE_ID)))
    fn = int(np.sum((p == REAL_ID) & (y == FAKE_ID)))
    fp = int(np.sum((p == FAKE_ID) & (y == REAL_ID)))
    tn = int(np.sum((p == REAL_ID) & (y == REAL_ID)))
    n = tp + fn + fp + tn

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    specificity = tn / (fp + tn) if (fp + tn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "n": n,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "accuracy": (tp + tn) / n if n else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2 if n else 0.0,
    }


def metrics_from_scores(labels, scores, threshold: float = 0.5) -> dict:
    """由真值标签和 fake 概率按阈值算指标（在 metrics_from_preds 基础上多带 threshold）。"""
    y = to_binary_labels(labels)
    s = np.asarray(scores, dtype=float).ravel()
    if len(y) != len(s):
        raise ValueError(f"labels 与 scores 长度不一致: {len(y)} vs {len(s)}")
    if not np.all(np.isfinite(s)):
        raise ValueError("分数中出现 NaN / inf，无法计算指标")

    preds = np.where(s >= threshold, FAKE_ID, REAL_ID)
    m = metrics_from_preds(y, preds)
    m["threshold"] = threshold
    return m


def per_label_accuracy(labels, preds) -> dict:
    """按真值标签分组算准确率：{"fake": x, "real": y}。某类无样本时该值为 0.0。"""
    y = to_binary_labels(labels)
    p = to_binary_labels(preds)
    if len(y) != len(p):
        raise ValueError(f"labels 与 preds 长度不一致: {len(y)} vs {len(p)}")

    res = {}
    for name, label_id in ((POSITIVE, FAKE_ID), (NEGATIVE, REAL_ID)):
        mask = y == label_id
        res[name] = float(np.mean(p[mask] == label_id)) if mask.any() else 0.0
    return res


def roc_auc(labels, scores) -> float:
    """ROC-AUC（不依赖 sklearn），正类是 fake。

    要求 fake / real 两类都存在 —— 单类时 AUC 无定义，直接抛错而不是返回 nan。
    """
    y = to_binary_labels(labels)
    s = np.asarray(scores, dtype=float).ravel()
    if len(y) != len(s):
        raise ValueError(f"labels 与 scores 长度不一致: {len(y)} vs {len(s)}")

    pos = s[y == FAKE_ID]
    neg = s[y == REAL_ID]
    if len(pos) == 0:
        raise ValueError("AUC 需要至少 1 条 fake 样本，当前 0 条")
    if len(neg) == 0:
        raise ValueError("AUC 需要至少 1 条 real 样本，当前 0 条")

    # 每对 (pos, neg)：pos 得分 > neg 得分记 1，相等记 0.5
    wins = 0.0
    for p in pos:
        wins += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return float(wins / (len(pos) * len(neg)))
