"""07_split_dataset：按 YAML 比例把候选窗切成 train/val/test。

输入：<out>/manifests/06_windows.jsonl
输出：<out>/manifests/{train,val,test}.jsonl + split_summary.json

规则：
  - 切分单位是 wav 文件：同一文件的所有窗只会进一个 split，杜绝泄漏
  - 在 stratify_by（默认 category + cluster_tag）组内分层切分
  - val/test 只保留对齐 eval_hop_sec 网格的窗，避免评估窗重叠
  - per_split_cap 可按 (category, split) 限制窗数，簇内按比例配额抽稀
  - 已有结果时必须加 --overwrite，不静默覆盖

输出每行字段：
    category / label / file_name / src_rel_path / cluster_tag / split /
    window_idx / start_sec / end_sec / speech_ratio / duration_sec

用法（在 service/preprocess 下）：
    python 07_split_dataset.py --output /data/ds_v1
    python 07_split_dataset.py --output /data/ds_v1 --run
    python 07_split_dataset.py --output /data/ds_v1 --run --overwrite
"""
import json
from collections import defaultdict

import numpy as np

from common import (
    Context,
    context_from_args,
    load_config,
    print_step_config,
    read_jsonl,
    step_parser,
    write_jsonl,
)

STEP_KEY = "step_07_split"
SPLITS = ("train", "val", "test")
VALID_STRATIFY = {"category", "label", "cluster_tag"}


def load_ratios(cfg: dict) -> dict[str, float]:
    raw = cfg.get("ratios")
    if not isinstance(raw, dict):
        raise ValueError(f"{STEP_KEY}.ratios 必须是映射")
    if set(raw) != set(SPLITS):
        raise ValueError(f"{STEP_KEY}.ratios 必须且只能包含 {SPLITS}，当前: {sorted(raw)}")
    ratios = {k: float(raw[k]) for k in SPLITS}
    if any(v < 0 for v in ratios.values()):
        raise ValueError(f"{STEP_KEY}.ratios 不能为负: {ratios}")
    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"{STEP_KEY}.ratios 之和必须为 1.0，当前 {total}")
    return ratios


def allocate_counts(n: int, ratios: dict[str, float]) -> dict[str, int]:
    """按比例分配 n 个文件，最大余数补齐；组内样本足够时保证各 split 至少 1 条。"""
    expected = {k: n * ratios[k] for k in SPLITS}
    counts = {k: int(expected[k]) for k in SPLITS}
    remainder = n - sum(counts.values())
    order = sorted(SPLITS, key=lambda k: expected[k] - counts[k], reverse=True)
    for k in order[:remainder]:
        counts[k] += 1

    if n >= 3:
        for k in SPLITS:
            if ratios[k] > 0 and counts[k] == 0:
                donor = max(SPLITS, key=lambda s: counts[s])
                if counts[donor] > 1:
                    counts[donor] -= 1
                    counts[k] += 1
    return counts


def align_to_hop(windows: list[dict], hop_sec: float) -> list[dict]:
    """只保留起点落在 hop 网格上的窗，并按网格去重。"""
    chosen: dict[int, dict] = {}
    for w in windows:
        grid = round(w["start_sec"] / hop_sec)
        if abs(w["start_sec"] - grid * hop_sec) > 1e-3:
            continue
        chosen.setdefault(grid, w)
    return [chosen[g] for g in sorted(chosen)]


def apply_cap(windows: list[dict], cap: int | None, rng: np.random.Generator) -> tuple[list[dict], int]:
    """按 cluster_tag 比例配额抽稀到 cap 个窗，返回 (保留窗, 丢弃数)。"""
    if cap is None or len(windows) <= cap:
        return windows, 0

    groups: dict[str, list[dict]] = defaultdict(list)
    for w in windows:
        groups[w["cluster_tag"]].append(w)

    total = len(windows)
    quota = {tag: min(int(len(g) * cap / total), len(g)) for tag, g in groups.items()}
    remaining = cap - sum(quota.values())
    while remaining > 0:
        progressed = False
        for tag in sorted(groups, key=lambda t: -len(groups[t])):
            if remaining == 0:
                break
            if quota[tag] < len(groups[tag]):
                quota[tag] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    kept: list[dict] = []
    for tag, g in groups.items():
        take = min(quota[tag], len(g))
        if take == len(g):
            kept.extend(g)
            continue
        idx = rng.choice(len(g), size=take, replace=False)
        kept.extend(g[i] for i in sorted(idx))
    return kept, total - len(kept)


def group_by_file(windows: list[dict]) -> dict[tuple[str, str], dict]:
    files: dict[tuple[str, str], dict] = {}
    for w in windows:
        key = (w["category"], w["src_rel_path"])
        if key not in files:
            files[key] = {
                "category": w["category"],
                "label": w["label"],
                "src_rel_path": w["src_rel_path"],
                "file_name": w["file_name"],
                "cluster_tag": w["cluster_tag"],
                "windows": [],
            }
        elif files[key]["cluster_tag"] != w["cluster_tag"]:
            raise ValueError(f"{key} 的簇标签不一致，06 清单可能被手工改过")
        files[key]["windows"].append(w)
    for f in files.values():
        f["windows"].sort(key=lambda w: w["start_sec"])
    return files


def run(ctx: Context) -> None:
    cfg = ctx.cfg[STEP_KEY]
    ratios = load_ratios(cfg)
    stratify_by = list(cfg.get("stratify_by", ["category", "cluster_tag"]))
    unknown = [f for f in stratify_by if f not in VALID_STRATIFY]
    if unknown:
        raise ValueError(f"stratify_by 只支持 {sorted(VALID_STRATIFY)}，不支持: {unknown}")

    eval_hop = float(cfg.get("eval_hop_sec", 1.0))
    if eval_hop <= 0:
        raise ValueError(f"{STEP_KEY}.eval_hop_sec 必须大于 0")
    caps_raw = cfg.get("per_split_cap") or {}
    if set(caps_raw) - set(SPLITS):
        raise ValueError(f"per_split_cap 只能包含 {SPLITS}，当前: {sorted(caps_raw)}")
    caps: dict[str, int | None] = {}
    for k in SPLITS:
        v = caps_raw.get(k)
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v <= 0):
            raise ValueError(f"per_split_cap.{k} 必须是正整数或 null，当前: {v!r}")
        caps[k] = v
    seed = int(cfg.get("seed", 42))

    windows = read_jsonl(ctx.windows_manifest)
    if not windows:
        raise ValueError(f"{ctx.windows_manifest} 为空")

    out_paths = {s: ctx.manifest_root / f"{s}.jsonl" for s in SPLITS}
    existing = [p for p in out_paths.values() if p.exists()]
    if existing and not ctx.overwrite:
        raise FileExistsError(
            "拆分结果已存在（防止静默覆盖）：\n  "
            + "\n  ".join(str(p) for p in existing)
            + "\n确认要覆盖请加 --overwrite"
        )

    rng = np.random.default_rng(seed)
    files = group_by_file(windows)

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for f in files.values():
        groups[tuple(f[k] for k in stratify_by)].append(f)

    assigned: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for key, flist in groups.items():
        flist = list(flist)
        rng.shuffle(flist)
        counts = allocate_counts(len(flist), ratios)
        cursor = 0
        for split in SPLITS:
            assigned[split].extend(flist[cursor:cursor + counts[split]])
            cursor += counts[split]

    split_windows: dict[str, list[dict]] = {s: [] for s in SPLITS}
    downgraded: list[dict] = []
    for split in SPLITS:
        for f in assigned[split]:
            wins = f["windows"]
            if split != "train":
                aligned = align_to_hop(wins, eval_hop)
                if not aligned:
                    downgraded.append({"split": split, "src_rel_path": f["src_rel_path"]})
                    aligned = [wins[0]]
                wins = aligned
            for w in wins:
                split_windows[split].append({**w, "split": split})

    dropped_by_cap: dict[str, int] = {}
    for split in SPLITS:
        by_cat: dict[str, list[dict]] = defaultdict(list)
        for w in split_windows[split]:
            by_cat[w["category"]].append(w)
        kept: list[dict] = []
        dropped = 0
        for _, ws in by_cat.items():
            kept_ws, n_drop = apply_cap(ws, caps[split], rng)
            kept.extend(kept_ws)
            dropped += n_drop
        kept.sort(key=lambda w: (w["category"], w["src_rel_path"], w["start_sec"]))
        split_windows[split] = kept
        dropped_by_cap[split] = dropped

    for split in SPLITS:
        if ratios[split] > 0 and not split_windows[split]:
            raise RuntimeError(
                f"{split} 没有可用窗（ratio={ratios[split]}）。"
                f"请检查样本量 / 比例 / eval_hop_sec 是否合理"
            )

    for split in SPLITS:
        write_jsonl(split_windows[split], out_paths[split])

    summary: dict = {
        "ratios": ratios,
        "seed": seed,
        "eval_hop_sec": eval_hop,
        "stratify_by": stratify_by,
        "per_split_cap": caps,
        "windows": {s: len(split_windows[s]) for s in SPLITS},
        "files": {s: len(assigned[s]) for s in SPLITS},
        "dropped_by_cap": dropped_by_cap,
        "eval_alignment_fallback": downgraded,
        "by_category": {},
    }
    for cat in ctx.categories.values():
        summary["by_category"][cat.name] = {
            s: sum(1 for w in split_windows[s] if w["category"] == cat.name)
            for s in SPLITS
        }

    summary_path = ctx.manifest_root / "split_summary.json"
    tmp = summary_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(summary_path)

    print("=== 拆分结果（按窗） ===")
    for cat in ctx.categories.values():
        counts = summary["by_category"][cat.name]
        print(f"[{cat.name}] train={counts['train']} val={counts['val']} test={counts['test']}")
    total = summary["windows"]
    print(f"[合计] train={total['train']} val={total['val']} test={total['test']}")
    if downgraded:
        print(f"⚠ {len(downgraded)} 条 wav 在 eval hop 网格上没有窗，已回退为整条首窗")
    if any(v for v in dropped_by_cap.values()):
        print(f"⚠ per_split_cap 抽稀丢弃: {dropped_by_cap}")
    print(f"\n输出目录: {ctx.manifest_root}")


def main():
    ap = step_parser("07_split_dataset：按比例切 train/val/test")
    ap.add_argument("--overwrite", action="store_true", help="允许覆盖已有 train/val/test.jsonl")
    args = ap.parse_args()

    cfg = load_config(args.config)
    print_step_config(cfg, STEP_KEY, args.config)
    if args.print_config:
        return
    if not cfg[STEP_KEY].get("enabled") and not args.run:
        print(f"{STEP_KEY}.enabled=false，跳过。加 --run 强制执行。")
        return

    ctx = context_from_args(args, overwrite=args.overwrite)
    run(ctx)


if __name__ == "__main__":
    main()
