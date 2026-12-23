"""预处理管线公共模块：配置加载、类别定义、路径上下文。

设计约定：
  - 输入 / 输出根目录只来自命令行，代码里不写任何数据集绝对路径
  - 类别（名称 / 原始子目录 / 标签 / duration JSON）全部来自 YAML
  - 派生目录固定为 <out>/wav、<out>/manifests、<out>/work
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PREPROCESS_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PREPROCESS_DIR / "pipeline_config.yaml"

STEP_KEYS = (
    "step_01_split",
    "step_02_trim",
    "step_03_vad",
    "step_04_cluster",
    "step_05_manifest",
    "step_06_window",
    "step_07_split",
)


@dataclass(frozen=True)
class Category:
    """一个类别（如 real/fake）的配置。"""

    name: str
    raw_subdir: str
    label: int
    duration_json: Path | None


@dataclass
class Context:
    """所有步骤共享的运行上下文。"""

    output_root: Path
    cfg: dict[str, Any]
    categories: dict[str, Category]
    input_root: Path | None = None
    overwrite: bool = False
    force_embed: bool = False
    force_compare: bool = False
    force_elbow: bool = False

    @property
    def wav_root(self) -> Path:
        return self.output_root / "wav"

    @property
    def work_root(self) -> Path:
        return self.output_root / "work"

    @property
    def manifest_root(self) -> Path:
        return self.output_root / "manifests"

    @property
    def split_work_dir(self) -> Path:
        return self.work_root / "01_split"

    @property
    def vad_dir(self) -> Path:
        return self.manifest_root / "03_vad"

    @property
    def cluster_dir(self) -> Path:
        return self.manifest_root / "04_cluster"

    @property
    def all_manifest(self) -> Path:
        return self.manifest_root / "05_all.jsonl"

    @property
    def windows_manifest(self) -> Path:
        return self.manifest_root / "06_windows.jsonl"

    def enabled(self, step_key: str) -> bool:
        return bool(self.cfg[step_key].get("enabled", False))

    def source_wav_dir(self, cat: Category) -> Path:
        """02 的取数目录：优先用 01 的拆声道产出，否则直接用原始输入。"""
        if self.enabled("step_01_split"):
            return self.split_work_dir / cat.name
        if self.input_root is None:
            raise ValueError("步骤 01 未启用时必须提供 --input")
        return self.input_root / cat.raw_subdir


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    import yaml

    p = Path(path) if path else DEFAULT_CONFIG_PATH
    if not p.is_file():
        raise FileNotFoundError(f"配置文件不存在: {p}")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"配置文件顶层必须是映射: {p}")
    missing = [k for k in STEP_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"配置缺少步骤段: {missing}")
    return cfg


def _parse_categories(raw: Any, config_path: Path) -> dict[str, Category]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError("配置 dataset.categories 必须是非空映射")

    cats: dict[str, Category] = {}
    labels: dict[int, str] = {}
    for name, spec in raw.items():
        if not isinstance(spec, dict):
            raise ValueError(f"类别 {name} 的配置必须是映射")
        raw_subdir = spec.get("raw_subdir")
        if not raw_subdir or not isinstance(raw_subdir, str):
            raise ValueError(f"类别 {name} 缺少 raw_subdir（相对 --input 的子目录）")

        label = spec.get("label")
        if isinstance(label, bool) or not isinstance(label, int):
            raise ValueError(f"类别 {name} 的 label 必须是整数，当前: {label!r}")
        if label in labels:
            raise ValueError(
                f"类别 {name} 与 {labels[label]} 的 label 重复（{label}），"
                f"标签会冲突，拒绝继续"
            )
        labels[label] = name

        duration_json = spec.get("duration_json")
        if duration_json:
            dj = Path(duration_json)
            if not dj.is_absolute():
                dj = (config_path.parent / dj).resolve()
            duration_json = dj
        else:
            duration_json = None

        cats[name] = Category(
            name=name,
            raw_subdir=raw_subdir,
            label=label,
            duration_json=duration_json,
        )
    return cats


def build_context(
    cfg: dict[str, Any],
    output_root: str | Path,
    input_root: str | Path | None = None,
    config_path: str | Path | None = None,
    overwrite: bool = False,
    force_embed: bool = False,
    force_compare: bool = False,
    force_elbow: bool = False,
) -> Context:
    dataset = cfg.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("配置缺少 dataset 段")
    config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    categories = _parse_categories(dataset.get("categories"), config_path)

    return Context(
        output_root=Path(output_root).resolve(),
        cfg=cfg,
        categories=categories,
        input_root=Path(input_root).resolve() if input_root else None,
        overwrite=overwrite,
        force_embed=force_embed,
        force_compare=force_compare,
        force_elbow=force_elbow,
    )


def context_from_args(args: argparse.Namespace, **flags: bool) -> Context:
    cfg = load_config(args.config)
    return build_context(
        cfg,
        output_root=args.output,
        input_root=getattr(args, "input", None),
        config_path=args.config,
        **flags,
    )


def list_wavs(root: Path, what: str) -> list[Path]:
    """递归列出 wav；目录缺失或为空都直接报错，避免静默产出空数据集。"""
    if not root.is_dir():
        raise FileNotFoundError(f"{what} 目录不存在: {root}")
    wavs = sorted(p for p in root.rglob("*.wav") if p.is_file())
    if not wavs:
        raise FileNotFoundError(f"{what} 下没有 wav 文件: {root}")
    return wavs


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"jsonl 不存在: {p}")
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows: list[dict[str, Any]], path: str | Path) -> None:
    """先写临时文件再原子替换，避免中途异常留下半截结果。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(p)


def step_parser(description: str, need_input: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default=None, help="yaml 配置路径，默认 pipeline_config.yaml")
    ap.add_argument("--output", required=True, help="数据集输出根目录")
    if need_input:
        ap.add_argument("--input", required=True, help="原始 wav 根目录")
    ap.add_argument("--print-config", action="store_true", help="只打印本步骤配置，不执行")
    ap.add_argument("--run", action="store_true", help="无视 enabled 开关强制执行")
    return ap


def print_step_config(cfg: dict[str, Any], step_key: str, config_path: str | Path | None) -> None:
    print(f"配置文件: {config_path or DEFAULT_CONFIG_PATH}")
    print("配置:", json.dumps(cfg[step_key], ensure_ascii=False, indent=2))
