# 推理服务架构设计

> 日期：2026-12-17（更新）
> 状态：已实现

## 一、设计目标

1. **生产端点和 benchmark 共用一条推理路径**，不造多个接口
2. **三阶段计时**：加载 → 预处理 → 推理，每段独立耗时
3. **日志隔离**：每次运行一个目录，多次运行、不同模型可横向对比
4. **窗口可缩短**：从 4s 逐步缩小，找最小可推理窗口长度

## 二、三层架构

```
┌─────────────────────────────────────────────────────┐
│  第1层：输入加载（因场景而异，故意分开）                │
│  ┌──────────────────┐  ┌──────────────────────┐   │
│  │ 生产：HTTP上传     │  │ benchmark：manifest   │   │
│  │ → temp文件        │  │ → seek(start_sec)     │   │
│  │ → load_wav_from   │  │ → load_wav_segment_   │   │
│  │   _file(读全量)    │  │   raw(只读window)     │   │
│  └───────┬──────────┘  └──────────┬───────────┘   │
│          │  raw + sr              │  raw + sr       │
├──────────┼──────────────────────────┼───────────────┤
│  第2层：预处理（共享，不重复）          │               │
│          ▼                          ▼               │
│     preprocess(raw, sr) → 16k单声道float32           │
│     （立体声→单声道、重采样、DC去除，不裁长度）          │
├─────────────────────────────────────────────────────┤
│  第3层：推理（共享，不重复）                            │
│     predict(wav, adapter) → InferenceResult           │
│     （调 adapter.predict → fake_prob → is_fake）      │
└─────────────────────────────────────────────────────┘
```

### 关键设计决策

| 层 | 谁负责 | 生产 | benchmark |
|----|--------|------|-----------|
| 输入加载 | 各自实现 | HTTP upload → temp file → `load_wav_from_file()` | manifest → `load_wav_segment_raw()` seek 只读一段 |
| 预处理 | **共享一个函数** `preprocess(raw, sr)` | 同一个函数 | 同一个函数 |
| 推理 | **共享一个函数** `predict(wav, adapter)` | 同一个函数 | 同一个函数 |
| 标签 | **都不在这层** | 不返回 | runner 自己从 manifest 读，事后贴日志 |

## 三、文件结构

```
service/
├── main.py                  # FastAPI 生产端点（调第2、3层）
├── predictor.py            # 共享 preprocess() + 两种加载方式
├── unified_predict.py       # 统一推理入口 InferenceResult + predict()
│                            # （注意：不叫 inference.py，避免与 ishiki 模型
│                            #   自带的 models/.../inference.py 模块名冲突）
├── adapters/
│   ├── base.py              # ModelAdapter 抽象基类
│   ├── wav2vec2_base.py     # wav2vec2-base 适配器
│   └── ishiki_deepfake.py  # ishiki-318M 适配器
├── benchmark/
│   ├── __init__.py
│   ├── runner.py            # CLI 入口
│   ├── manifest_loader.py   # 读 manifest → 样本列表
│   └── log_writer.py        # 写 run_meta/samples/summary
└── docs/
    └── architecture.md      # 本文档

logs/benchmark/              # 运行日志（gitignore，不入库）
└── <timestamp>_<model>_win<window>/
    ├── run_meta.json        # 运行配置快照
    ├── samples.jsonl        # 逐条明细
    └── summary.json         # 聚合统计
```

### 命名踩坑记录

- 统一推理入口最初命名为 `inference.py`，但 ishiki 适配器 `load()` 内部执行
  `from inference import create_predictor`（模型自带的 inference.py）。
  Python 按模块名 `inference` 解析时，会先命中已 import 的 service 版本，导致
  `ImportError: cannot import name 'create_predictor'`。
- 解决：改名为 `unified_predict.py`，彻底避开模块名冲突。
- 后续新增 service 顶层模块时，先确认不与模型自带脚本重名。

## 四、核心代码契约

### 4.1 预处理（predictor.py）

```python
def preprocess(raw: np.ndarray, sr: int) -> np.ndarray:
    """立体声→单声道、重采样到16k、DC去除。不裁长度。"""

def load_wav_from_file(p) -> np.ndarray:
    """生产用：读完整文件 → preprocess。"""

def load_wav_segment_raw(p, start_sec, window_sec) -> tuple[np.ndarray, int, float]:
    """benchmark 用：seek 到 start_sec 只读一段，不做预处理。"""
```

### 4.2 推理（unified_predict.py）

```python
@dataclass
class InferenceResult:
    fake_prob: float       # 0~1
    is_fake: bool          # fake_prob >= threshold
    model: str

def predict(wav: np.ndarray, adapter: ModelAdapter,
            threshold: float = 0.5) -> InferenceResult:
    """统一推理入口。不知道也不关心标签。"""
```

### 4.3 适配器（adapters/base.py）

```python
class ModelAdapter(ABC):
    name: str
    def load(self) -> None: ...
    def infer_raw(self, wav) -> ...: ...
    def to_fake_prob(self, raw) -> float: ...
    def predict(self, wav) -> float: ...
```

## 五、取数规则

- **不随机**：按 manifest 顺序从头取前 N 条，保证可复现
- `--category mix`（默认）：fake 取 limit 条 + real 取 limit 条 = **2N 条**
- `--category fake`：只取 fake，N 条
- `--category real`：只取 real，N 条
- 未启用 shuffle / seed 参数（无随机需求，避免冗余）

## 六、计时粒度

每条样本分三段独立计时，用 `time.perf_counter()`：

| 阶段 | 起止点 | 对应线上环节 |
|------|--------|--------------|
| `t_load_ms` | 打开文件 → 读到 raw waveform | 通话流取包 |
| `t_preprocess_ms` | raw → (N,) float32 16k 单声道 | 特征前处理 |
| `t_infer_ms` | 进模型 → 出 fake_prob | 模型推理 |

## 七、warmup

GPU 第一次推理有 CUDA context 初始化、kernel 编译、显存分配等一次性开销。
第一条样本的 `t_infer` 可能飙到 200ms，而稳态只有几十 ms。

**执行逻辑（不浪费数据）**：
1. 先白跑前 N 条（结果不进日志），消化 GPU 首次开销
2. 然后**全部样本从头正式跑一遍**（包括刚白跑的那 N 条，正式计时进日志）

参数：`--warmup 3`（设 0 关闭）。

## 八、窗口策略

- 提取长度由 `--window N` 决定，从 manifest 的 `segments[0].start_sec` 开始
- **不强制裁剪/补零到 64600**，喂多少就是多少
- 各适配器内部决定如何处理不同长度（wav2vec2 feature_extractor 原生支持变长）
- 边界：`start_sec + window_sec > duration_sec` 时记 warning，不报错
- 边界：`start_sec > duration_sec` 直接报错（数据异常，不静默通过）

## 九、日志格式

### run_meta.json

```json
{
  "run_id": "20261217_143012_wav2vec2-base_win4.0",
  "timestamp": "2026-12-17T14:30:12",
  "model_name": "wav2vec2-base",
  "model_dir": "...",
  "device": "cuda:0",
  "window_sec": 4.0,
  "num_samples": 500,
  "fake_count": 250,
  "real_count": 250,
  "git_hash": "a1b2c3d",
  "git_dirty": false,
  "notes": "首批冒烟"
}
```

### samples.jsonl（每行一条）

```json
{
  "idx": 12,
  "file_name": "ygxt_...wav",
  "gt_label": "fake",
  "start_sec": 0.0,
  "requested_window_sec": 4.0,
  "actual_window_sec": 4.0,
  "t_load_ms": 12.34,
  "t_preprocess_ms": 3.21,
  "t_infer_ms": 45.67,
  "t_total_ms": 61.22,
  "fake_prob": 0.8732,
  "pred_label": "fake",
  "correct": true,
  "warning": null
}
```

### summary.json

```json
{
  "accuracy": 0.924,
  "confusion_matrix": {"TP": 230, "FN": 20, "FP": 18, "TN": 232},
  "phase_stats_ms": {
    "t_load":        {"mean": 12.3, "median": 11.8, "p95": 18.2, "max": 35.1},
    "t_preprocess":  {"mean": 3.1,  "median": 2.9,  "p95": 4.5,  "max": 8.2},
    "t_infer":       {"mean": 45.6, "median": 44.1, "p95": 58.3, "max": 92.0}
  },
  "per_label_accuracy": {"fake": 0.920, "real": 0.928}
}
```

## 十、CLI 用法

```bash
cd /home/zimeng/work/projects/TTS/service/benchmark

# 默认 mix：fake 250 条 + real 250 条 = 500 条，wav2vec2，4s 窗
python runner.py --model wav2vec2 --window 4.0 --limit 250

# 换 ishiki 跑同一批数据（日志自动按目录名隔离）
python runner.py --model ishiki --window 4.0 --limit 250

# 找最短可推理窗口
python runner.py --model wav2vec2 --window 2.0 --limit 250
python runner.py --model wav2vec2 --window 3.0 --limit 250

# 只跑 fake 子集
python runner.py --model wav2vec2 --window 4.0 --category fake --limit 500

# 关 warmup
python runner.py --model wav2vec2 --window 4.0 --warmup 0
```

### 参数一览

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model` | `wav2vec2` / `ishiki` | 必填 |
| `--window` | 窗口长度（秒），从 manifest 的 start_sec 开始截取 | 4.0 |
| `--limit` | 每个类别取多少条 | 全部 |
| `--category` | `fake` / `real` / `mix` | `mix` |
| `--warmup` | GPU 热身条数（前 N 条白跑，不进日志） | 3 |
| `--notes` | 备注，写入 run_meta.json | 空 |
