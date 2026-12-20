"""FastAPI 服务入口：接收音频文件，返回 fake_prob。

启动方式：
    cd /home/zimeng/work/projects/TTS/service
    conda activate xtuner-env
    uvicorn main:app --host 0.0.0.0 --port 8000

测试：
    python test_client.py
"""
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from audio_io import load_wav_from_file
from unified_predict import predict
from adapters.wav2vec2_base import Wav2Vec2BaseAdapter
from config_loader import load_service_config

app = FastAPI(title="TTS Fake Detection Service", version="0.3")

# ---- 启动时加载配置（阈值 / 模型路径 / 设备全部来自 yaml）----
cfg = load_service_config()

# ---- 全局单例：启动时加载模型，服务全程复用 ----
adapter = Wav2Vec2BaseAdapter(model_dir=cfg.model_dir, device=cfg.device)
adapter.load()
adapter.threshold = cfg.threshold_primary   # 用 yaml 里的阈值覆盖类属性默认值


class DetectResult(BaseModel):
    raw_score: float        # 模型原始分数（wav2vec2=softmax prob，ishiki=logit）
    fake_prob: float        # 归一化概率
    is_fake: bool           # fake_prob >= threshold_primary 判为合成
    verdict: str            # "tts" / "real" / "suspect"（三层判决）
    model: str              # 当前用的哪个模型
    threshold: float        # 当前用的主阈值


@app.get("/health")
def health():
    return {"status": "ok", "model": adapter.name}


@app.post("/detect", response_model=DetectResult)
async def detect(audio: UploadFile = File(...)):
    """接收一个音频文件（wav/mp3/flac），返回 fake_prob。"""
    suffix = audio.filename.split(".")[-1] if audio.filename else "wav"
    data = await audio.read()

    if len(data) == 0:
        raise HTTPException(status_code=400, detail="空文件")

    # 写到临时文件，复用已验证的 load_wav_from_file（自动处理重采样）
    with tempfile.NamedTemporaryFile(suffix=f".{suffix}", delete=True) as f:
        f.write(data)
        f.flush()
        try:
            wav = load_wav_from_file(f.name)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"音频解析失败: {e}")

    result = predict(wav, adapter, suspect_range=(cfg.suspect_lower, cfg.suspect_upper))
    return DetectResult(
        raw_score=result.raw_score,
        fake_prob=result.fake_prob,
        is_fake=result.is_fake,
        verdict=result.verdict,
        model=result.model,
        threshold=result.threshold,
    )
