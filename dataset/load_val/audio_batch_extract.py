"""把已下载的 zip 按类别解压到 raw_real / raw_fake。

目录约定：
    真人接听*.zip      -> raw_real/    （真人接听=真）
    语音助手接听*.zip  -> raw_fake/    （语音助手接听=假）

只处理文件名含 "seed42_500" 的批次（旧的手工试跑包 001/002 不纳入）。
在项目根目录运行：
    python3 dataset/load_val/audio_batch_extract.py
"""

import zipfile
from pathlib import Path

BASE_DIR = Path("dataset/load_val/seed_42_zip")

# (zip 文件名前缀, 解压目标目录)
CATEGORY_MAP = {
    "真人接听": BASE_DIR / "raw_real",
    "语音助手接听": BASE_DIR / "raw_fake",
}

# 只解压这批，避免旧包混入
ZIP_GLOB = "*seed42_1000*.zip"


def extract_one(zip_path: Path, dest_dir: Path) -> int:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"{zip_path} 损坏，首个异常文件: {bad}")
        zf.extractall(dest_dir)
        return len(zf.namelist())


def main() -> None:
    total = 0
    for prefix, dest_dir in CATEGORY_MAP.items():
        zips = sorted(BASE_DIR.glob(f"{prefix}_{ZIP_GLOB}"))
        if not zips:
            raise FileNotFoundError(f"{BASE_DIR} 下找不到 {prefix}_{ZIP_GLOB}")

        print(f"[{prefix}] -> {dest_dir}，共 {len(zips)} 个 zip")
        for zp in zips:
            count = extract_one(zp, dest_dir)
            total += count
            print(f"  {zp.name}：解压 {count} 个文件")

    print(f"全部完成，共解压 {total} 个 wav（raw_real=真人，raw_fake=语音助手）")


if __name__ == "__main__":
    main()
