"""FastAPI 服务入口：接收音频文件，返回 fake_prob。

启动方式：
    cd /home/zimeng/work/projects/TTS/service
    conda activate xtuner-env
    uvicorn main:app --host 0.0.0.0 --port 8000

测试：
    python test_client.py
"""
import io
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from predictor import predictor, load_wav

app = FastAPI(title="TTS Fake Detection Service", version="0.1")


class DetectResult(BaseModel):
    fake_prob: float       # 0~1，越高越像 TTS 合成
    is_fake: bool          # fake_prob >= 0.5 判为合成
    model: str             # 当前用的哪个模型


@app.get("/health")
def health():
    return {"status": "ok", "model": "wav2vec2-base"}


@app.post("/detect", response_model=DetectResult)
async def detect(audio: UploadFile = File(...)):
    """接收一个音频文件（wav/mp3/flac），返回 fake_prob。"""
    suffix = audio.filename.split(".")[-1] if audio.filename else "wav"
    data = await audio.read()

    if len(data) == 0:
        raise HTTPException(status_code=400, detail="空文件")

    # 写到临时文件，复用已验证的 load_wav（自动处理重采样）
    with tempfile.NamedTemporaryFile(suffix=f".{suffix}", delete=True) as f:
        f.write(data)
        f.flush()
        try:
            wav = load_wav(f.name)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"音频解析失败: {e}")

    prob = predictor.predict(wav)
    return DetectResult(
        fake_prob=round(prob, 4),
        is_fake=prob >= 0.5,
        model="wav2vec2-base",
    )
