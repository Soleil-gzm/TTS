"""run_pipeline：预处理管线唯一入口。

一条命令按顺序执行 01-07，路径只由命令行给出：
    python run_pipeline.py --input /path/to/raw_wav --output /path/to/dataset_out

所有类别、比例、算法参数都来自 YAML（默认 pipeline_config.yaml）。
"""
import argparse
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path

PREPROCESS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PREPROCESS_DIR))

from common import DEFAULT_CONFIG_PATH, build_context, load_config  # noqa: E402


@dataclass(frozen=True)
class Step:
    code: str
    key: str
    filename: str
    desc: str


STEPS = (
    Step("01", "step_01_split", "01_split_channels.py", "拆声道"),
    Step("02", "step_02_trim", "02_trim_no_ring_tail.py", "去响铃/归位"),
    Step("03", "step_03_vad", "03_label_speech.py", "VAD 打标"),
    Step("04", "step_04_cluster", "04_cluster_speakers.py", "说话人聚类"),
    Step("05", "step_05_manifest", "05_build_manifest.py", "汇总清单"),
    Step("06", "step_06_window", "06_sliding_window.py", "生成候选窗"),
    Step("07", "step_07_split", "07_split_dataset.py", "按比例切分"),
)
STEP_BY_CODE = {s.code: s for s in STEPS}


def parse_steps(spec: str) -> list[str]:
    codes: list[str] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"--steps 范围非法: {part}")
            codes.extend(f"{i:02d}" for i in range(lo, hi + 1))
        else:
            codes.append(f"{int(part):02d}")

    unknown = [c for c in codes if c not in STEP_BY_CODE]
    if unknown:
        raise ValueError(f"--steps 含未知步骤 {unknown}，可选: {sorted(STEP_BY_CODE)}")
    return sorted(set(codes))


def select_steps(args: argparse.Namespace) -> list[str]:
    if args.steps and args.from_step is not None:
        raise ValueError("--steps 与 --from-step 不能同时使用")
    if args.steps:
        return parse_steps(args.steps)
    if args.from_step is not None:
        if args.from_step < 1 or args.from_step > 7:
            raise ValueError("--from-step 必须在 1-7 之间")
        return [s.code for s in STEPS if int(s.code) >= args.from_step]
    return [s.code for s in STEPS]


def load_step_module(filename: str):
    """按文件路径加载数字开头的步骤脚本（不能用常规 import）。"""
    path = PREPROCESS_DIR / filename
    spec = importlib.util.spec_from_file_location(f"preprocess_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载步骤脚本: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    ap = argparse.ArgumentParser(description="预处理管线：01-07 自动执行")
    ap.add_argument("--input", default=None, help="原始 wav 根目录（跑 01/02 时必填）")
    ap.add_argument("--output", required=True, help="数据集输出根目录")
    ap.add_argument("--config", default=None, help="yaml 配置路径，默认 pipeline_config.yaml")
    ap.add_argument("--steps", default=None, help='只跑指定步骤，如 "4,6-7"')
    ap.add_argument("--from-step", type=int, default=None, help="从第几步开始跑到 07")
    ap.add_argument("--overwrite", action="store_true", help="允许覆盖已有 train/val/test.jsonl")
    ap.add_argument("--force-embed", action="store_true", help="04 强制重新提取 embedding")
    ap.add_argument("--compare", action="store_true", help="03 额外跑 VAD 方法对比")
    ap.add_argument("--print-config", action="store_true", help="只打印配置与计划")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不执行")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.print_config:
        print(json.dumps(cfg, ensure_ascii=False, indent=2))
        return

    selected = select_steps(args)
    if any(c in ("01", "02") for c in selected) and not args.input:
        ap.error("跑 01/02 时必须提供 --input")

    ctx = build_context(
        cfg,
        output_root=args.output,
        input_root=args.input,
        config_path=args.config,
        overwrite=args.overwrite,
        force_embed=args.force_embed,
        force_compare=args.compare,
    )

    print("[计划]")
    print(f"  配置     : {args.config or DEFAULT_CONFIG_PATH}")
    print(f"  input    : {ctx.input_root or '(不适用)'}")
    print(f"  output   : {ctx.output_root}")
    print(f"  wav      : {ctx.wav_root}")
    print(f"  manifests: {ctx.manifest_root}")
    for step in STEPS:
        if step.code not in selected:
            continue
        state = "执行" if ctx.enabled(step.key) else "跳过（enabled=false）"
        print(f"  {step.code} {step.desc:<10} {state}")

    if args.dry_run:
        print("\n[dry-run] 未执行任何步骤")
        return

    for step in STEPS:
        if step.code not in selected or not ctx.enabled(step.key):
            continue
        print(f"\n===== {step.code} {step.desc} =====")
        module = load_step_module(step.filename)
        try:
            module.run(ctx)
        except Exception:
            print(f"\n[失败] 步骤 {step.code} {step.desc}", file=sys.stderr)
            raise

    print("\n[完成]")
    print(f"  wav      : {ctx.wav_root}")
    print(f"  manifests: {ctx.manifest_root}")
    if "07" in selected and ctx.enabled("step_07_split"):
        for split in ("train", "val", "test"):
            print(f"  {split:<8} : {ctx.manifest_root / f'{split}.jsonl'}")


if __name__ == "__main__":
    main()
