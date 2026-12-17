"""按固定随机种子，从真人/语音助手两类样本中各随机抽取 500 条，
每批 50 条循环调用批量下载接口，分 zip 落盘。

在项目根目录运行：
    python3 dataset/load_val/audio_batch_download_balanced.py
"""

import json
import random
import zipfile
from pathlib import Path

import requests

API_URL = "http://172.16.10.198:61920/audio/download/batch"

BASE_DIR = Path("dataset/load_val")
SEED = 42
PER_CATEGORY = 1000  # 每类抽取条数
BATCH_SIZE = 50  # 接口单次最多下载 50 条

# (样本 JSON 文件名, 输出 zip 命名前缀)
CATEGORIES = [
    ("真人接听.json", "真人接听"),
    ("语音助手接听.json", "语音助手接听"),
]


def load_filenames(json_name: str) -> list[str]:
    sample_file = BASE_DIR / json_name
    with sample_file.open(encoding="utf-8") as f:
        samples = json.load(f)
    filenames = [item["recording"] for item in samples]
    if len(filenames) < PER_CATEGORY:
        raise ValueError(f"{sample_file} 只有 {len(filenames)} 条，不足 {PER_CATEGORY} 条")
    return filenames


def download_batch(filenames: list[str], zip_path: Path) -> None:
    with requests.post(
        API_URL,
        json={"filenames": filenames},
        stream=True,
        timeout=(5, 120),
    ) as response:
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "")
        if not content_type.startswith("application/zip"):
            raise RuntimeError(f"接口未返回 ZIP，Content-Type={content_type}")

        with zip_path.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)

    # 下载完立即校验 zip 完整性，损坏直接报错，不静默放过
    bad_file = zipfile.ZipFile(zip_path).testzip()
    if bad_file is not None:
        raise RuntimeError(f"{zip_path} 损坏，首个异常文件: {bad_file}")


def main() -> None:
    # 局部随机生成器，不污染全局随机状态；同 seed + 同输入顺序 => 结果可复现
    rng = random.Random(SEED)

    for json_name, zip_prefix in CATEGORIES:
        pool = load_filenames(json_name)
        picked = rng.sample(pool, PER_CATEGORY)  # 无放回抽样，天然去重
        print(f"[{zip_prefix}] 池子 {len(pool)} 条，随机抽取 {len(picked)} 条（seed={SEED}）")

        for batch_idx, start in enumerate(range(0, PER_CATEGORY, BATCH_SIZE), start=1):
            batch = picked[start : start + BATCH_SIZE]
            zip_path = BASE_DIR / f"{zip_prefix}_seed{SEED}_{PER_CATEGORY}_{batch_idx:02d}.zip"
            download_batch(batch, zip_path)
            print(f"[{zip_prefix}] 批次 {batch_idx}：{len(batch)} 条 -> {zip_path}")

    print("全部完成：真人 500 条 + 语音助手 500 条")


if __name__ == "__main__":
    main()
