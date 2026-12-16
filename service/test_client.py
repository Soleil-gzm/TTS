"""测试客户端：往本地服务发一个音频文件，打印返回结果。

先启动服务（另一个终端）：
    uvicorn main:app --host 0.0.0.0 --port 8000

然后运行：
    python test_client.py
"""
import sys
import requests

URL = "http://127.0.0.1:8011/detect"

# 用 dataset/fake_tts 里的第一条 mp3 测试；也可传文件路径当参数
default_file = "/home/zimeng/work/projects/TTS/dataset/fake_tts/tts_001.mp3"
audio_path = sys.argv[1] if len(sys.argv) > 1 else default_file

print(f"发送: {audio_path}")
with open(audio_path, "rb") as f:
    resp = requests.post(URL, files={"audio": f})

print(f"状态码: {resp.status_code}")
print(f"返回: {resp.json()}")
