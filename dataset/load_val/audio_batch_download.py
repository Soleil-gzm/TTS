import json
from pathlib import Path

import requests

api_url = "http://172.16.10.198:61920/audio/download/batch"
sample_file = Path("dataset/load_val/真人接听.json")
zip_file = Path("dataset/load_val/真人接听_002.zip")

with sample_file.open(encoding="utf-8") as f:
    samples = json.load(f)

filenames = [item["recording"] for item in samples[51:100]]
if not filenames:
    raise ValueError("样本 JSON 中没有录音文件名")

with requests.post(
    api_url,
    json={"filenames": filenames},
    stream=True,
    timeout=(5, 120),
) as response:
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "")
    if not content_type.startswith("application/zip"):
        raise RuntimeError(f"接口未返回 ZIP，Content-Type={content_type}")

    with zip_file.open("wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)

print(f"已保存到 {zip_file}")