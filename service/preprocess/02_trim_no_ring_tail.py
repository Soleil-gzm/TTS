"""02_trim_no_ring_tail：按 JSON 的 duration 保留 wav 末尾，并统一归位到 <out>/wav。

输入：01 的产出（01 未启用时用 <input>/<raw_subdir>）
输出：<out>/wav/<category>/**/*.wav

两种模式（YAML step_02_trim.mode）：
  - json_tail：以文件名为 key 查 JSON 的 duration（秒），从末尾往前保留该长度；
               数据缺失 / 时长明显不符直接报错，不静默通过
  - none：只做归位（hardlink，跨盘时退化为复制），不裁剪

用法（在 service/preprocess 下）：
    python 02_trim_no_ring_tail.py --input /data/raw --output /data/ds_v1
    python 02_trim_no_ring_tail.py --input /data/raw --output /data/ds_v1 --run
"""
import json
import os
import shutil
import wave
from pathlib import Path

from common import (
    Context,
    Category,
    context_from_args,
    list_wavs,
    load_config,
    print_step_config,
    step_parser,
)

STEP_KEY = "step_02_trim"


def load_duration_map(json_path: Path, key_field: str, duration_field: str) -> dict[str, float]:
    if not json_path.is_file():
        raise FileNotFoundError(f"duration JSON 不存在: {json_path}")
    records = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"{json_path} 顶层必须是数组")

    dur_map: dict[str, float] = {}
    for r in records:
        name = r.get(key_field)
        dur = r.get(duration_field)
        if not name or dur is None:
            raise ValueError(f"{json_path.name} 存在缺 {key_field}/{duration_field} 的条目: {r}")
        if isinstance(dur, bool) or not isinstance(dur, (int, float)) or dur <= 0:
            raise ValueError(f"{json_path.name} {duration_field} 非法 ({dur}) for {name}")
        dur_map[str(name)] = float(dur)
    if not dur_map:
        raise ValueError(f"{json_path} 没有可用条目")
    return dur_map


def lookup_duration(dur_map: dict[str, float], src: Path, json_path: Path) -> float:
    """优先按完整文件名查，其次按不带扩展名的 stem 查。"""
    for key in (src.name, src.stem):
        if key in dur_map:
            return dur_map[key]
    raise KeyError(f"{src.name} 在 {json_path.name} 中找不到对应 duration")


def trim_one(src: Path, dst: Path, duration_sec: float) -> None:
    """保留末尾 duration_sec 秒，保持原采样率 / 位深 / 声道。"""
    with wave.open(str(src), "rb") as w:
        nch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        nframes = w.getnframes()
        if nframes == 0:
            raise RuntimeError(f"{src.name}: 空 wav")
        total_sec = nframes / sr
        keep_frames = int(round(duration_sec * sr))
        if keep_frames > nframes:
            diff = duration_sec - total_sec
            if diff <= 1.0:
                print(f"  ⚠ {src.name}: wav {total_sec:.3f}s < JSON {duration_sec:.3f}s"
                      f"（差 {diff:.3f}s），按 wav 全长保留")
                keep_frames = nframes
            else:
                raise RuntimeError(
                    f"{src.name}: wav 实际时长 {total_sec:.3f}s 远短于 JSON duration "
                    f"{duration_sec:.3f}s（差 {diff:.3f}s），拒绝静默处理"
                )
        w.setpos(nframes - keep_frames)
        tail = w.readframes(keep_frames)

    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), "wb") as wo:
        wo.setnchannels(nch)
        wo.setsampwidth(sw)
        wo.setframerate(sr)
        wo.writeframes(tail)


def publish_one(src: Path, dst: Path) -> None:
    """不改内容地归位：优先 hardlink，跨盘时复制。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def process_category(ctx: Context, cat: Category, mode: str, key_field: str,
                     duration_field: str) -> int:
    src_dir = ctx.source_wav_dir(cat)
    wavs = list_wavs(src_dir, f"类别 {cat.name} 的上游 wav 目录")
    out_dir = ctx.wav_root / cat.name
    print(f"\n[{cat.name}] {len(wavs)} 个文件  ({src_dir} -> {out_dir})")

    dur_map = None
    if mode == "json_tail":
        if cat.duration_json is None:
            raise ValueError(
                f"类别 {cat.name} 未配置 duration_json，但 step_02_trim.mode=json_tail"
                f"（如不需要裁剪请改成 mode: none）"
            )
        dur_map = load_duration_map(cat.duration_json, key_field, duration_field)

    for i, src in enumerate(wavs):
        rel = src.relative_to(src_dir)
        dst = out_dir / rel
        if mode == "json_tail":
            duration = lookup_duration(dur_map, src, cat.duration_json)
            trim_one(src, dst, duration)
        else:
            publish_one(src, dst)
        if (i + 1) % 200 == 0:
            print(f"  已处理 {i+1}/{len(wavs)}")

    print(f"  完成 {len(wavs)} 个 ✓")
    return len(wavs)


def run(ctx: Context) -> None:
    cfg = ctx.cfg[STEP_KEY]
    mode = cfg.get("mode", "json_tail")
    if mode not in ("json_tail", "none"):
        raise ValueError(f"{STEP_KEY}.mode 只能是 json_tail/none，当前: {mode}")
    key_field = cfg.get("key_field", "recording")
    duration_field = cfg.get("duration_field", "duration")

    total = 0
    for cat in ctx.categories.values():
        total += process_category(ctx, cat, mode, key_field, duration_field)
    print(f"\n全部完成：{total} 个文件 -> {ctx.wav_root}")


def main():
    ap = step_parser("02_trim_no_ring_tail：去响铃 / wav 归位", need_input=True)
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
