"""01_split_channels：把原始立体声 wav 拆成单声道，统一到 work/01_split 下。

输入：<input>/<raw_subdir>/**/*.wav（类别与子目录来自 YAML）
输出：<out>/work/01_split/<category>/**/*.wav

规则：
  - 立体声：只保留配置的 channel（left/right）
  - 单声道：原样复制（后续步骤无需为单声道数据单独开关）
  - 非 16bit PCM / 超过 2 声道：直接报错，不静默跳过

用法（在 service/preprocess 下）：
    python 01_split_channels.py --input /data/raw --output /data/ds_v1
    python 01_split_channels.py --input /data/raw --output /data/ds_v1 --run
"""
import shutil
import wave
from pathlib import Path

import numpy as np

from common import (
    Context,
    context_from_args,
    list_wavs,
    load_config,
    print_step_config,
    step_parser,
)

STEP_KEY = "step_01_split"


def split_one(src: Path, dst: Path, channel: str) -> str:
    """拆单个 wav，返回 'split' / 'mono'。"""
    with wave.open(str(src), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())

    if sw != 2:
        raise ValueError(f"{src.name}: 非 16bit PCM (sampwidth={sw})，不支持")

    dst.parent.mkdir(parents=True, exist_ok=True)

    if nch == 1:
        shutil.copy2(src, dst)
        return "mono"
    if nch != 2:
        raise ValueError(f"{src.name}: 声道数 {nch} 不支持（仅支持 1/2）")

    pcm = np.frombuffer(raw, dtype=np.int16).reshape(-1, 2)
    data = pcm[:, 0 if channel == "left" else 1]

    with wave.open(str(dst), "wb") as wo:
        wo.setnchannels(1)
        wo.setsampwidth(2)
        wo.setframerate(sr)
        wo.writeframes(data.tobytes())
    return "split"


def run(ctx: Context) -> None:
    cfg = ctx.cfg[STEP_KEY]
    channel = cfg.get("channel", "left")
    if channel not in ("left", "right"):
        raise ValueError(f"{STEP_KEY}.channel 只能是 left/right，当前: {channel}")
    if ctx.input_root is None:
        raise ValueError("01 需要 --input")

    total = {"split": 0, "mono": 0}
    for cat in ctx.categories.values():
        src_dir = ctx.input_root / cat.raw_subdir
        wavs = list_wavs(src_dir, f"类别 {cat.name} 的原始目录")
        out_dir = ctx.split_work_dir / cat.name
        print(f"\n[{cat.name}] {len(wavs)} 个文件  ({src_dir} -> {out_dir})")

        counts = {"split": 0, "mono": 0}
        for i, src in enumerate(wavs):
            rel = src.relative_to(src_dir)
            kind = split_one(src, out_dir / rel, channel)
            counts[kind] += 1
            total[kind] += 1
            if (i + 1) % 200 == 0:
                print(f"  已处理 {i+1}/{len(wavs)}")
        print(f"  完成：拆声道 {counts['split']}，单声道直通 {counts['mono']}")

    print(f"\n全部完成：拆声道 {total['split']}，单声道直通 {total['mono']}")
    print(f"输出目录: {ctx.split_work_dir}")


def main():
    ap = step_parser("01_split_channels：拆声道", need_input=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    print_step_config(cfg, STEP_KEY, args.config)
    if args.print_config:
        return
    if not cfg[STEP_KEY].get("enabled") and not args.run:
        print(f"{STEP_KEY}.enabled=false，跳过。加 --run 强制执行。")
        return

    ctx = context_from_args(args)
    run(ctx)


if __name__ == "__main__":
    main()
