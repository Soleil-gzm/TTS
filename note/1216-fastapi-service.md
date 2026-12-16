# FastAPI 服务开发速查笔记（TTS 真伪检测服务）

> 写于 1216，背景：已搭好离线版服务骨架（service/ 目录），明天要和张博士对接。
> 这篇只记"你亲手要操作的东西"，理论部分少，命令为主。

---

## 一、服务结构（已建好）

```
TTS/service/
├── main.py          # FastAPI 入口：/detect（收文件返回fake_prob）、/health
├── predictor.py     # 模型全局加载一次 + 推理（复用 notebook 的 load_wav）
└── test_client.py   # 测试客户端：发一个 mp3/wav 给服务
```

**核心设计**：模型在服务启动时加载一次（predictor = Predictor()），之后常驻内存，每个请求只做推理。
**换模型**：改 predictor.py 里的 `MODEL_DIR` → 重启 uvicorn（必须重启，模型不会热加载）。

---

## 二、日常操作速查卡（贴显示器）

```
【启动服务】
    cd /home/zimeng/work/projects/TTS/service
    conda activate xtuner-env
    uvicorn main:app --host 0.0.0.0 --port 8011

【停止服务】
    前台跑时：Ctrl + C
    找不到终端：kill $(lsof -t -i:8011)
    （先查谁占用：lsof -i :8011）

【测试服务】（另开一个终端）
    cd /home/zimeng/work/projects/TTS/service
    python test_client.py                      # 默认发 tts_001.mp3
    python test_client.py /path/to/xxx.wav     # 发指定文件

【交互式页面】（浏览器打开，手动上传文件测试）
    http://127.0.0.1:8011/docs
```

---

## 三、IP 地址：谁能访问你的服务

| 地址 | 是什么 | 谁能用 |
|---|---|---|
| `127.0.0.1` | 本机回环 | 只有你自己 |
| `172.16.9.76` | 这台机器的内网 IP（已实测） | 同一公司内网的人（张博士） |
| 公网 IP | 互联网地址 | 当前不暴露（172.16 是私有网段，好事，服务不暴露公网） |

- **自己测试**：`http://127.0.0.1:8011/docs` 或 `http://172.16.9.76:8011/docs` 都行
- **给张博士用**：发 `http://172.16.9.76:8011/detect`，前提是同内网 + 防火墙没挡 8011 端口
- 查自己 IP 命令：`hostname -I`

---

## 四、接口约定（现在的 + 明天要和张博士确认的）

### 现在已实现的（离线版）

```
POST /detect
  入参：  audio 文件（wav/mp3/flac 任意）
  返回：  {
            "fake_prob": 0.0003,    # 0~1，越高越像 TTS 合成
            "is_fake": false,       # fake_prob >= 0.5 判为合成
            "model": "wav2vec2-base"
          }

GET /health
  返回：{"status": "ok"}   # 用来探活
```

### 明天要和张博士确认的（没确认前写不了实时版）

1. **他发什么**：完整文件（现在这种 POST）？还是实时流式 PCM 包（每100ms一段）？
2. **返回多快**：4秒音频一次性判？还是边说边判（每200ms出一个概率）？
3. **返回什么**：只要 fake_prob？还是要 is_fake 标签？阈值 θ 定多少？
4. **部署在哪**：就跑在这台 4090 机器？还是要搬到别的服务器？
5. **他怎么调**：Python 脚本？curl？要不要 token 鉴权？
6. **"接不同模型"**：随时切换（base↔ishiki）？还是启动时配好一个就行？

---

## 五、踩过的坑（已记录，别再踩）

### 坑1：极性反了（冒烟测试 2 条就抓到）
- 现象：TTS 返回 fake_prob=0.0003（判成真人），真人返回 0.996（判成合成）
- 教训：**新模型上线前必须先各发 1 条 TTS + 1 条真人，看返回方向对不对**
- 这就是 notebook 里说的"先冒烟测试再跑全量"，服务化了也一样

### 坑2：端口被占用
- 8000 端口被别的进程占了，返回 404 是打到了别的服务上
- 现在固定用 8011；启动报 `address already in use` 时，先 `lsof -i :端口` 查占用

### 坑3：conda activate 失败
- 直接 `conda activate` 报 "Run 'conda init'"
- 解决：先 `source ~/miniconda3/etc/profile.d/conda.sh` 再 activate
  （写在启动脚本里的话用这行开头）

---

## 六、PCM 是什么（张博士可能提到的术语）

PCM（脉冲编码调制）= 最原始的音频数据：把声音波形按采样率切成数字点。
- 16kHz PCM = 每秒 16000 个数字点（每个 int16 或 float32）
- mp3/wav 都是 PCM 的"压缩打包版"；实时通话直接传 PCM 流（不能等编解码，太慢）
- 如果张博士说"我发实时 PCM 包"= 每 100ms 发 1600 个数字，你要边收边拼
- 现阶段：先用离线版跑通，PCM 流式是第二阶段

---

## 七、下一步路线图

```
今天/明天：
  [x] 离线 POST 版跑通（已完成）
  [ ] 和张博士确认接口形态（带着这篇笔记的第四节问题清单去）
  [ ] 解决极性反的问题（确认模型输出方向，必要时 fake_prob = 1 - prob）

下周（按确认结果）：
  [ ] 如果要实时 → 加 WebSocket 接口（~60行代码）
  [ ] 如果要多模型切换 → 加 /reload 接口或配置文件
  [ ] 延时 benchmark：测单条请求从进来到返回多少 ms
```
