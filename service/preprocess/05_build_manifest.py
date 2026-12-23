"""05_build_manifest：把各类别的簇标签合并成一份统一清单。

输入：<out>/manifests/04_cluster/cluster_tags.jsonl
输出：<out>/manifests/05_all.jsonl

职责：
  - 校验 category / label 与 YAML 一致（防止标签坐标系被悄悄改掉）
  - 校验 src_rel_path 指向的 wav 真实存在
  - 去重并排序，作为 06 / 07 唯一的数据来源

用法（在 service/preprocess 下）：
    python 05_build_manifest.py --output /data/ds_v1
    python 05_build_manifest.py --output /data/ds_v1 --run
"""
from common import (
    Context,
    context_from_args,
    load_config,
    print_step_config,
    read_jsonl,
    step_parser,
    write_jsonl,
)

STEP_KEY = "step_05_manifest"
REQUIRED_FIELDS = (
    "category",
    "label",
    "file_name",
    "src_rel_path",
    "duration_sec",
    "segments",
    "cluster_tag",
)


def run(ctx: Context) -> None:
    src = ctx.cluster_dir / "cluster_tags.jsonl"
    if not src.is_file():
        raise FileNotFoundError(f"缺少 {src}，请先跑 04_cluster_speakers.py")
    records = read_jsonl(src)
    if not records:
        raise ValueError(f"{src} 为空")

    seen: set[tuple[str, str]] = set()
    per_cat: dict[str, int] = {name: 0 for name in ctx.categories}

    for r in records:
        missing = [k for k in REQUIRED_FIELDS if k not in r]
        if missing:
            raise KeyError(f"{src.name} 记录缺少字段 {missing}: {r.get('file_name')}")

        cat_name = r["category"]
        if cat_name not in ctx.categories:
            raise ValueError(f"记录里的类别 {cat_name!r} 不在 YAML categories 中")
        expect_label = ctx.categories[cat_name].label
        if int(r["label"]) != expect_label:
            raise ValueError(
                f"{cat_name}/{r['file_name']} 的 label={r['label']} 与 YAML 配置 "
                f"{expect_label} 不一致，拒绝继续"
            )

        duration = r["duration_sec"]
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration <= 0:
            raise ValueError(f"{cat_name}/{r['file_name']} duration_sec 非法: {duration}")
        if not isinstance(r["segments"], list):
            raise ValueError(f"{cat_name}/{r['file_name']} segments 必须是数组")

        wav = ctx.wav_root / r["src_rel_path"]
        if not wav.is_file():
            raise FileNotFoundError(f"清单里的 wav 不存在: {wav}")

        key = (cat_name, r["src_rel_path"])
        if key in seen:
            raise ValueError(f"清单存在重复记录: {cat_name}/{r['src_rel_path']}")
        seen.add(key)
        per_cat[cat_name] += 1

    for name, count in per_cat.items():
        if count == 0:
            raise ValueError(f"类别 {name} 在清单中没有记录，拒绝产出不完整数据集")

    records.sort(key=lambda r: (r["category"], r["src_rel_path"]))
    write_jsonl(records, ctx.all_manifest)

    print("=== 汇总 ===")
    for name, count in per_cat.items():
        clusters = {r["cluster_tag"] for r in records if r["category"] == name}
        print(f"[{name}] {count} 条, {len(clusters)} 个簇")
    print(f"\n统一清单: {ctx.all_manifest}")


def main():
    ap = step_parser("05_build_manifest：合并统一清单")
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
