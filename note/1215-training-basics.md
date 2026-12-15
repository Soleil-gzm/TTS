# 二分类器训练入门笔记（针对 TTS/真人 真伪检测）

> 写于 1215，背景：已完成 7 个候选模型的零样本打分评测，下一步要"冻结骨干 + 训练自己的分类头"。这篇笔记把训练相关的基础知识按"你要做什么 → 需要懂什么 → 怎么看 → 你的任务用哪些"组织起来。

---

## 一、你的任务到底在干什么

### 1.1 一句话定义

输入一段 16kHz 的语音（≈4 秒，64600 采样点），模型输出一个分数：**这段语音是 TTS 合成的概率**。

- 标签 1 = TTS 合成（fake）
- 标签 0 = 真人录音（real）

这是最标准的**二分类（binary classification）**任务。

### 1.2 你用的"冻结+分类头"是什么意思

一个深度学习模型 = 骨干（backbone）+ 分类头（head）。

- **骨干**：比如 wav2vec2-base，负责把语音波形变成 768 维的特征向量。这部分**预训练模型已经学好了**，我们不动它（冻结）。
- **分类头**：一个简单的线性层 `nn.Linear(768, 2)`，负责把 768 维特征映射成 [P(real), P(fake)] 两个概率。这部分**随机初始化，我们只训练它**。

为什么这么做：
- 骨干已经见了几十万小时语音，特征提取能力很强（我们评测 AUC 0.92 就证明了）；
- 分类头只有 768×2+2 ≈ 1538 个参数，你的 478 条数据足够训；
- 训练快、显存省、不容易过拟合。

---

## 二、训练前必须搞懂的概念

### 2.1 标签（Label）

每条训练数据有一个标准答案："这段语音是 fake 还是 real"。

- `y = 1` → TTS 合成
- `y = 0` → 真人录音

**你必须先确认 label 顺序**。模型输出 logit[0] 对应 fake 还是 real，搞反了整个训练全错（1214.md 里踩过的坑）。

### 2.2 Loss（损失函数）

训练的本质：让模型输出的分数和真实标签之间的"差距"越来越小。这个差距叫 loss。

二分类最常用 **Cross-Entropy Loss（交叉熵）**：

```
loss = -[y * log(p_fake) + (1-y) * log(p_real)]
```

- 如果 y=1（真的是 fake），但模型输出 p_fake=0.1 → loss 很大，惩罚模型；
- 如果 y=1，模型输出 p_fake=0.9 → loss 很小，奖励模型。

**怎么看 loss**：
- 训练集 loss 持续下降 → 模型在学；
- 验证集 loss 下降到某个点后开始上升 → **过拟合**，该停了；
- 训练 loss 根本不降 → 学习率不对 / 标签反了 / 骨干没冻住。

### 2.3 Batch Size（批大小）

一次喂给模型多少条语音。你之前评测时用的 bs=4。

- batch 太小（1~2）：训练震荡，不稳；
- batch 太大（64+）：显存吃紧，泛化可能变差；
- 你的数据量小（478 条），**bs=4~8 比较合适**。

### 2.4 Learning Rate（学习率）

每次更新参数的"步长"。分类头训练一般用 `1e-4 ~ 1e-3`。

- 太大：loss 震荡不收敛；
- 太小：学不动，loss 降得极慢。

### 2.5 Epoch（轮次）

把整个训练集完整过一遍叫 1 个 epoch。你的 478 条数据，1 个 epoch ≈ 120 个 batch（bs=4）。

- 分类头训练通常 5~20 个 epoch 就够；
- 太多 epoch 会过拟合。

### 2.6 训练集 / 验证集 / 测试集

你手头 478 条数据不能全用来训练，要切开：

| 集合 | 用途 | 建议比例 |
|---|---|---|
| 训练集 train | 训练分类头 | 70%（≈334 条） |
| 验证集 val | 训练过程中看泛化、选最优 epoch | 15%（≈72 条） |
| 测试集 test | 训练完最终评估，**只碰一次** | 15%（≈72 条） |

**关键原则**：测试集绝对不能参与训练和调参。否则你就是"考试前看了答案"，指标虚高。

---

## 三、训练时怎么判断模型"合不合适"

### 3.1 看 Loss 曲线（最重要的第一张图）

训练时画两条曲线：
- 蓝色 = 训练 loss
- 橙色 = 验证 loss

**三种典型形状**：

```
形状1：理想                      形状2：欠拟合                   形状3：过拟合
loss                            loss                           loss
 │  ───╲                         │ ╲___                          │    ╱─
 │      ╲___                      │   ╲___                        │   ╱
 │         ╲___                  │      ╲___                     │  ╱
 │             ╲___            │          ╲___                │ ╱
 └────────────── epoch          └──────────── epoch            └────────── epoch
 训练和验证都降，趋缓              两条都降不下来                 训练降，验证先降后升
 → 正常训练                      → 学习率/模型问题              → 该早停了
```

**你要做的**：在验证 loss 最低点保存模型权重，而不是训练 loss 最低点。

### 3.2 看预测分布直方图

训练完后，把验证集的 fake_prob 画成直方图：

- **理想**：fake 的堆在 0.9+，real 的堆在 0.1-，中间有明显间隔；
- **不好**：两堆挤在 0.5 附近 → 模型没分清；
- **危险**：fake 和 real 都堆在同一个值（比如都 0.99）→ 输出塌缩，和评测时那两个"淘汰模型"一样。

### 3.3 看混淆矩阵

把预测结果列成 2×2 表格：

|  | 预测=real | 预测=fake |
|---|---|---|
| **真实=real** | TN（真真人，判真人）✅ | FP（真真人，判合成）❌ |
| **真实=fake** | FN（真合成，判真人）❌ | TP（真合成，判合成）✅ |

你的业务（1214.md 张博士说的）：**不能把真人误杀成 TTS** → **FP 要尽量少**。

---

## 四、判断指标有哪些？各自什么含义？

这是你最关心的部分。按"计算方式 → 含义 → 你的任务怎么用"组织：

### 4.1 Accuracy（准确率）

```
Accuracy = (TP + TN) / 全部样本
```

**含义**：所有样本里，判对了多少。

**陷阱**：你的数据是 100 fake + 378 real = 478 条，类别不平衡（real 占 79%）。如果模型全部预测"real"，Accuracy = 79%，看起来很高，但**一个 TTS 都没抓出来**。

**你的任务不能只看 Accuracy**。

### 4.2 Precision（精确率）

```
Precision = TP / (TP + FP)
```

**含义**：模型说是 fake 的那些里，真的是 fake 的比例。

**你的业务**：张博士说"判为 TTS 就一定要是 TTS" → **Precision 是第一优先级**。
- Precision = 0.95 → 模型说"这是 TTS"，有 95% 把握是对的，只有 5% 误杀真人。

### 4.3 Recall（召回率）

```
Recall = TP / (TP + FN)
```

**含义**：所有真的 fake 里，被模型抓出来了多少。

**你的业务**：Recall 低 = 大量 TTS 漏网，等于没干活。

### 4.4 F1 Score

```
F1 = 2 * (Precision * Recall) / (Precision + Recall)
```

**含义**：Precision 和 Recall 的调和平均，一个数综合看两者。

**什么时候用**：你不知道该优先 Precision 还是 Recall 时，看 F1 做参考。**但你的业务明确 Precision 优先，所以 F1 只是辅助**。

### 4.5 AUC（ROC 曲线下面积）⭐ 你的核心指标

**含义**：把所有可能的判定阈值扫一遍，模型区分 fake 和 real 的整体能力。

- AUC = 0.5 → 瞎猜
- AUC = 0.7 → 有点区分
- AUC = 0.85+ → 好
- AUC = 0.95+ → 很强

**为什么 AUC 是你的核心指标**：
- 它不依赖你选什么阈值（0.5？0.9？）；
- 它衡量的是"模型给 fake 的分数是否普遍高于 real"这个**排序能力**；
- 你之前评测 7 个模型用的就是 AUC（ishiki 0.974, base 0.924）。

**训练后看 AUC**：训练完的分类头 AUC 应该 ≥ 零评测时的 AUC。如果训练完 AUC 反而降了，说明过拟合或数据切分有问题。

### 4.6 EER（等错误率）⭐ 音频真伪检测行业标准

**含义**：把"误杀真人率（FPR）"和"漏抓 TTS 率（FNR）"调到相等时的那个错误率。

- EER = 5% → 模型在这个平衡点上，5% 的真人被误杀、5% 的 TTS 漏掉；
- EER = 50% → 等于瞎猜（1214.md 里你踩过的坑）。

**为什么音频真伪检测用 EER**：这个领域（ASVspoof 挑战赛）十几年的传统就是 EER，跨模型对比、跨论文对比都用它。你的模型如果将来要和别人的比，EER 是通用语言。

**AUC 和 EER 的关系**：AUC 越高，EER 越低，两者负相关。一般 AUC 0.95 ≈ EER 5%。

### 4.7 阈值（Threshold）

模型输出一个概率 p_fake，你要定一个阈值 θ：
- p_fake ≥ θ → 判 fake
- p_fake < θ → 判 real

**怎么选阈值**：
- 默认 θ=0.5；
- 你的业务"不能误杀真人" → 把 θ 调高（比如 0.8），只有模型非常确定时才判 fake；
- 调阈值不改变模型本身，只改变判定的保守程度。

---

## 五、你的任务到底需要看哪些指标

按优先级排序：

| 优先级 | 指标 | 为什么 | 你的目标 |
|---|---|---|---|
| ⭐⭐⭐ | **AUC** | 衡量整体区分能力，不受阈值影响 | 训练后 ≥ 0.92（不低于零评测） |
| ⭐⭐⭐ | **Precision** | 业务要求"判 TTS 必须是 TTS" | ≥ 0.90（可调阈值实现） |
| ⭐⭐ | **Recall** | 不能漏太多 TTS | ≥ 0.70（可调阈值平衡） |
| ⭐⭐ | **EER** | 行业标准，方便和别人比 | ≤ 8% |
| ⭐ | **F1** | 综合参考 | 辅助 |
| ⚠️ | Accuracy | 类别不平衡时会骗人 | 只作参考，不作决策 |

**实操建议**：
1. 训练时盯着 **验证集 AUC**，AUC 最高点保存模型；
2. 训练完在测试集上算 **AUC + Precision + Recall + EER**；
3. 根据业务调阈值 θ，在 Precision ≥ 0.90 的前提下尽量拉高 Recall；
4. 画一张 ROC 曲线（横轴 FPR，纵轴 TPR），曲线越靠左上角越好。

---

## 六、训练流程设计（你的具体步骤）

### Step 1：准备数据

- 把 478 条数据按 70/15/15 切成 train/val/test；
- **切分时分层抽样**（stratified）：保证 train/val/test 里 fake:real 的比例都是 100:378 ≈ 1:4；
- 每条数据预处理（重采样 16kHz、裁到 64600）已经做好了，直接复用。

### Step 2：搭模型

```python
from transformers import AutoModelForAudioClassification
import torch.nn as nn

# 加载预训练骨干
model = AutoModelForAudioClassification.from_pretrained(
    "/home/zimeng/work/projects/TTS/models/deepfake-audio-detector-wav2vec2"
)

# 冻结骨干（特征提取部分）
for param in model.wav2vec2.parameters():
    param.requires_grad = False

# 替换分类头（随机初始化）
model.classifier = nn.Linear(768, 2)   # 768 是 base 的 hidden_size
```

### Step 3：训练循环

```python
optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=1e-4)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(20):
    model.train()
    for batch in train_loader:
        logits = model(batch.wav).logits
        loss = loss_fn(logits, batch.label)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    
    # 验证
    model.eval()
    val_auc = compute_auc(val_loader)
    if val_auc > best_auc:
        save(model)   # 保存最优
```

### Step 4：评估

在测试集上算 AUC / Precision / Recall / EER，和零评测基线对比：
- 如果训练后 AUC > 零评测 AUC → 分类头训出来了；
- 如果差不多 → 分类头没学到东西，可能学习率不对；
- 如果反而降了 → 过拟合，减少 epoch 或加 dropout。

---

## 七、常见坑（基于你之前的经历）

| 坑 | 现象 | 怎么避免 |
|---|---|---|
| **标签反了** | loss 不降 / AUC ≈ 0.5 | 训练前先打印 10 条样本的 label 和预测，确认方向 |
| **骨干没冻住** | 显存爆炸 / 训练极慢 | `requires_grad = False` 后打印 `sum(p.requires_grad)` 确认只有分类头在训练 |
| **测试集漏进训练** | 指标虚高，实际部署差 | 切分时固定 random seed，测试集单独存放 |
| **类别不平衡** | 模型全预测 real，Accuracy 79% 但没用 | 用 `class_weight` 或 focal loss；别只看 Accuracy |
| **过拟合** | train AUC 0.99，val AUC 0.7 | 早停（early stopping）、减小 epoch、分类头加 dropout |
| **阈值没调** | 模型 AUC 0.95 但业务指标差 | 根据业务定 θ，不是 0.5 |

---

## 八、一页速查表

```
你的任务：二分类（TTS vs 真人），冻结骨干 + 训分类头

训练时看：  训练 loss ↓，验证 loss ↓ → 正常
            验证 loss 上升 → 早停

评估时看：  AUC（核心）≥ 0.92
            Precision ≥ 0.90（业务要求）
            Recall ≥ 0.70
            EER ≤ 8%

调参时：    阈值 θ 调高 → Precision↑ Recall↓
            学习率 1e-4 起步，不行再调
            epoch 5~20，看验证 AUC 早停

数据切分：  70% train / 15% val / 15% test，分层抽样
            测试集只碰一次
```
