"""04_cluster_speakers：按说话人 / 信道多样性聚类，只打簇标签。

输入：<out>/manifests/03_vad/manifest_<category>_<method>.jsonl
输出：<out>/manifests/04_cluster/
        cluster_embeddings_<category>.npy   每条 wav 的 ECAPA embedding
        cluster_tags.jsonl                  03 记录 + cluster_id / cluster_tag
        cluster_summary.json                K、每簇样本数、silhouette

设计：
  - 每个类别独立 KMeans，不跨类别聚类
  - tag 格式 "<category>_c<K>"，不同类别编号互相独立
  - 只打标签、不抽样；数量控制统一交给 07_split_dataset.py

用法（在 service/preprocess 下）：
    python 04_cluster_speakers.py --output /data/ds_v1
    python 04_cluster_speakers.py --output /data/ds_v1 --run
    python 04_cluster_speakers.py --output /data/ds_v1 --elbow --run
    python 04_cluster_speakers.py --output /data/ds_v1 --run --force-embed
"""
import json
import os
import wave
from pathlib import Path

# 强制 HuggingFace / SpeechBrain 走离线模式，不校验远程文件
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("SPEECHBRAIN_SKIP_DOWNLOAD", "1")

import numpy as np

from common import (
    Context,
    Category,
    context_from_args,
    load_config,
    print_step_config,
    read_jsonl,
    step_parser,
    write_jsonl,
)

STEP_KEY = "step_04_cluster"
TARGET_SR = 16000  # ECAPA 输入统一到 16k


# ---------------- wav 读取 ----------------
def read_wav_pcm(path: Path):
    """读 16bit PCM wav，返回 (16k, samples_float32[-1,1])。只读。"""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"{path.name}: 非 16bit PCM (sampwidth={sw})")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch == 2:
        pcm = pcm.reshape(-1, 2).mean(axis=1)
    if sr != TARGET_SR:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, TARGET_SR)
        pcm = resample_poly(pcm, TARGET_SR // g, sr // g).astype(np.float32)
    return TARGET_SR, pcm


# ---------------- 说话人 embedding 提取 ----------------
_ecapa_model = None
_ecapa_model_dir = None


def get_ecapa(model_dir: str | None = None):
    """懒加载 SpeechBrain ECAPA-TDNN，全局单例。"""
    global _ecapa_model, _ecapa_model_dir
    target_dir = model_dir or _ecapa_model_dir
    if _ecapa_model is None or (target_dir and target_dir != _ecapa_model_dir):
        import torch
        from speechbrain.inference.speaker import SpeakerRecognition

        _ecapa_model = SpeakerRecognition.from_hparams(
            source=target_dir,
            savedir=target_dir,
            run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"},
            overrides={"pretrained_path": target_dir},
        )
        _ecapa_model_dir = target_dir
    return _ecapa_model


def embed_one(path: Path, model_dir: str | None = None) -> np.ndarray:
    """提取单条 wav 的 192 维说话人 embedding（L2 归一化）。"""
    import torch

    model = get_ecapa(model_dir)
    _, pcm = read_wav_pcm(path)
    t = torch.from_numpy(pcm).float().unsqueeze(0)  # (1, T)
    lengths = torch.tensor([1.0])
    emb = model.encode_batch(t, lengths)  # (1, 1, 192)
    v = emb.squeeze().cpu().numpy().astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


# ---------------- 取数 ----------------
def load_manifest(ctx: Context, cat: Category, method: str) -> list[dict]:
    p = ctx.vad_dir / f"manifest_{cat.name}_{method}.jsonl"
    if not p.is_file():
        raise FileNotFoundError(
            f"VAD manifest 不存在: {p}，请先跑 03_label_speech.py（method={method}）"
        )
    recs = read_jsonl(p)
    if not recs:
        raise ValueError(f"{p} 为空")
    for r in recs:
        if "src_rel_path" not in r:
            raise KeyError(f"{p} 的记录缺少 src_rel_path: {r.get('file_name')}")
    return recs


# ---------------- K 选择 ----------------
def choose_k(X: np.ndarray, k_range: tuple[int, int]) -> tuple[int, dict]:
    """扫 K，silhouette 最大者胜出。"""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    ks = list(range(k_range[0], k_range[1] + 1))
    inertias, sils = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=8, random_state=42).fit(X)
        inertias.append(float(km.inertia_))
        sils.append(float(silhouette_score(X, km.labels_)))
    best_k = ks[int(np.argmax(sils))]
    return best_k, {"ks": ks, "inertia": inertias, "silhouette": sils}


def select_k(X: np.ndarray, k_fixed: int | None, elbow_range: tuple[int, int]) -> tuple[int, dict | None]:
    n = len(X)
    if k_fixed is not None:
        best_k = int(k_fixed)
        if best_k < 1 or best_k > n:
            raise ValueError(f"k_fixed={best_k} 超出样本数范围 [1, {n}]")
        return best_k, None
    if n < 3:
        return 1, None
    lo = max(2, int(elbow_range[0]))
    hi = min(int(elbow_range[1]), n - 1)
    if lo > hi:
        return 1, None
    return choose_k(X, (lo, hi))


# ---------------- 主流程 ----------------
def run(ctx: Context) -> None:
    cfg = ctx.cfg[STEP_KEY]
    method = ctx.cfg["step_03_vad"].get("method", "webrtcvad")
    k_fixed = cfg.get("k_fixed")
    elbow_range = tuple(cfg.get("elbow_range", [2, 20]))
    model_dir = cfg.get("ecapa_model_dir") or None

    ctx.cluster_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    tag_records: list[dict] = []

    for cat in ctx.categories.values():
        recs = load_manifest(ctx, cat, method)
        n = len(recs)
        print(f"\n=== [{cat.name}] {n} 条 ===")

        emb_path = ctx.cluster_dir / f"cluster_embeddings_{cat.name}.npy"
        if emb_path.is_file() and not ctx.force_embed:
            X = np.load(emb_path)
            if X.shape[0] != n:
                raise RuntimeError(
                    f"{emb_path.name} 缓存 {X.shape[0]} 条，与 manifest {n} 条不一致；"
                    f"请加 --force-embed 重新提取"
                )
            print(f"  复用已有 embedding: {emb_path.name} shape={X.shape}")
        else:
            print(f"  提取 embedding (ECAPA-TDNN, model={model_dir or 'speechbrain默认'} )...")
            embs = []
            for i, r in enumerate(recs):
                embs.append(embed_one(ctx.wav_root / r["src_rel_path"], model_dir=model_dir))
                if (i + 1) % 100 == 0:
                    print(f"    {i+1}/{n}")
            X = np.stack(embs)
            np.save(emb_path, X)

        best_k, k_scores = select_k(X, k_fixed, elbow_range)
        print(f"  选定 K={best_k}")

        if ctx.force_elbow:
            summary[cat.name] = {"n": n, "best_k": best_k}
            if k_scores is not None:
                summary[cat.name]["k_scores"] = k_scores
            continue

        if best_k == 1:
            labels = np.zeros(n, dtype=int)
        else:
            from sklearn.cluster import KMeans

            labels = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X).labels_

        cluster_counts = {int(k): int((labels == k).sum()) for k in range(best_k)}
        print(f"  各 cluster 样本数: {cluster_counts}")

        for r, lab in zip(recs, labels):
            rec = dict(r)
            rec["cluster_id"] = int(lab)
            rec["cluster_tag"] = f"{cat.name}_c{int(lab)}"
            tag_records.append(rec)

        summary[cat.name] = {
            "n": n,
            "best_k": best_k,
            "cluster_counts": cluster_counts,
        }
        if k_scores is not None:
            summary[cat.name]["k_scores"] = k_scores

    if ctx.force_elbow:
        print("\n--elbow 模式：只输出 K 选择结果，不写 cluster_tags.jsonl")
    else:
        tag_path = ctx.cluster_dir / "cluster_tags.jsonl"
        if tag_records:
            write_jsonl(tag_records, tag_path)
            print(f"\n簇标签已写: {tag_path}")

    summary_path = ctx.cluster_dir / "cluster_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"汇总已写: {summary_path}")


def main():
    ap = step_parser("04_cluster_speakers：说话人聚类 + 簇标签")
    ap.add_argument("--elbow", action="store_true", help="只跑 K 选择，不写簇标签")
    ap.add_argument("--force-embed", action="store_true", help="强制重新提取 embedding")
    args = ap.parse_args()

    cfg = load_config(args.config)
    print_step_config(cfg, STEP_KEY, args.config)
    if args.print_config:
        return
    if not cfg[STEP_KEY].get("enabled") and not args.run and not args.elbow:
        print(f"{STEP_KEY}.enabled=false，跳过。加 --run 或 --elbow 强制执行。")
        return

    if args.elbow:
        ctx = context_from_args(args, force_embed=args.force_embed, force_elbow=True)
    else:
        ctx = context_from_args(args, force_embed=args.force_embed)
    run(ctx)


if __name__ == "__main__":
    main()
